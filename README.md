# Causal Inference & Decision Optimization System

An offline decision-support system for estimating the causal impact of targeted discounts on subscription retention and translating those estimates into actionable treatment policies.

This project focuses on **incremental impact**, not correlation — answering whether an intervention changes user behavior and where it creates business value.

---

## Why This Project Exists

Predictive models identify *who might churn*.  
Causal models help determine *what actions actually improve retention*.

The objective is to estimate treatment effects from observational data and use those estimates to guide constrained business decisions.

**Core Question:**

> What is the incremental effect of offering a discount, and which users should receive it to maximize expected value under a fixed budget?

---

## System Overview

```
Observational Data
        ↓
Causal Inference
- Doubly robust ATE estimation
- Causal forest for heterogeneous effects
- Confidence intervals
        ↓
Diagnostics
- Overlap checks
- Covariate balance
- Sensitivity analysis
        ↓
Decision Policy
- Expected value objective
- Budget constraints
- Conservative treatment rule
        ↓
Deployment Artifact
- Streamlit dashboard or batch decision table
```

---

## Approach

### Data

A synthetic dataset simulates a subscription environment with:

- Non-random treatment assignment  
- Behavioral and tenure signals  
- Heterogeneous treatment responses  

Synthetic data enables validation of causal recovery. In real-world settings, where ground truth is unknowable, this workflow would be complemented by sensitivity analysis and controlled experiments.

---

### Causal Estimation

The system applies established methods for observational causal inference:

- **Doubly robust estimation** for average treatment effects  
- **Causal forests** to capture non-linear heterogeneity  
- **Bootstrap intervals** to quantify uncertainty  

These techniques reduce bias while making modeling assumptions explicit.

---

### Diagnostics

To assess estimate reliability, the project includes:

- Propensity score overlap checks  
- Post-adjustment covariate balance  
- Sensitivity analysis for potential hidden confounding  

These diagnostics improve transparency but do not prove causality — conclusions remain conditional on assumptions.

---

### Decision Optimization

Treatment recommendations are derived from a simple objective:

```
Expected Value = (Estimated Retention Lift × Revenue) − Treatment Cost
```

The resulting policy:

- treats users with positive expected value  
- respects budget constraints  
- incorporates uncertainty through conservative estimates  

The output is an exportable decision table suitable for marketing or growth workflows.

---

## Deployment

The system is structured as a **production-style offline workflow**, reflecting how causal models are commonly used in practice.

Supported outputs:

- Streamlit dashboard for internal exploration  
- Batch pipeline generating treatment recommendations  
- CSV decision tables for downstream tools  

This project is intended as a decision-support resource rather than a real-time inference service.

---

## When This Approach Is Useful

This framework is most appropriate when randomized experiments are expensive, slow, or operationally difficult.

Typical applications include:

- Pre-experiment targeting  
- Policy simulation  
- Observational program evaluation  

It should complement — not replace — controlled experiments whenever those are feasible.

---

## Limitations

Like all observational causal analyses, this system relies on assumptions that cannot be fully verified:

- Major confounders are observed  
- Sufficient treatment overlap exists  
- Units do not interfere with one another  

Potential risks include distribution shift, hidden confounding, and model misspecification. In practice, these would be mitigated through staged rollouts, monitoring, and periodic experimental validation.

---

## Repository Structure

```
causal_decision_system/
├── data/                # Synthetic data generation
├── models/              # Causal estimation and policy logic
├── evaluation/          # Diagnostics
├── deployment/          # Dashboard / batch workflow
├── requirements.txt
└── README.md
```

---

## Running the Project

### Install dependencies

```bash
pip install -r requirements.txt
```

### Launch the dashboard

```bash
streamlit run deployment/streamlit_app.py
```

---

## What This Project Demonstrates

- Understanding of causal inference vs predictive modeling  
- Ability to connect statistical estimates to business decisions  
- Awareness of assumptions and methodological limits  
- Structured reasoning under uncertainty  
- Experience designing deployable analytical workflows  

---

## Summary

This project presents a practical approach to estimating treatment effects from observational data and translating those estimates into policies that support better decision-making.

The emphasis is on incremental impact, transparency of assumptions, and alignment between statistical methods and real-world business objectives.
