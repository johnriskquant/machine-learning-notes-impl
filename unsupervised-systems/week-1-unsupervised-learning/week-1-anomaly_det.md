# Unsupervised Learning: Anomaly Detection

## Table of Contents
- [1. Introduction to Anomaly Detection](#1-introduction-to-anomaly-detection)
- &emsp;[1.1 Core Intuition and the Aircraft Engine Example](#11-core-intuition-and-the-aircraft-engine-example)
- &emsp;[1.2 Density Estimation Framework](#12-density-estimation-framework)
- &emsp;[1.3 Commercial and Industrial Applications](#13-commercial-and-industrial-applications)
- [2. The Gaussian (Normal) Distribution](#2-the-gaussian-normal-distribution)
- &emsp;[2.1 Definition, Bell Curve, and Parameters](#21-definition-bell-curve-and-parameters)
- &emsp;[2.2 Parameter Estimation (Maximum Likelihood)](#22-parameter-estimation-maximum-likelihood)
- [3. Multi-Feature Anomaly Detection Algorithm](#3-multi-feature-anomaly-detection-algorithm)
- &emsp;[3.1 Joint Density Model and Feature Independence](#31-joint-density-model-and-feature-independence)
- &emsp;[3.2 Step-by-Step Algorithm](#32-step-by-step-algorithm)
- &emsp;[3.3 Worked 2D Numerical Example](#33-worked-2d-numerical-example)
- [4. Developing and Evaluating an Anomaly Detection System](#4-developing-and-evaluating-an-anomaly-detection-system)
- &emsp;[4.1 Real-Number Evaluation and Dataset Splits](#41-real-number-evaluation-and-dataset-splits)
- &emsp;[4.2 Alternative Split for Ultra-Scarce Anomalies](#42-alternative-split-for-ultra-scarce-anomalies)
- &emsp;[4.3 Evaluation Metrics for Skewed Distributions](#43-evaluation-metrics-for-skewed-distributions)
- [5. Anomaly Detection vs. Supervised Learning](#5-anomaly-detection-vs-supervised-learning)
- &emsp;[5.1 Decision Framework](#51-decision-framework)
- &emsp;[5.2 Domain Comparison Matrix](#52-domain-comparison-matrix)
- [6. Feature Engineering and Error Analysis](#6-feature-engineering-and-error-analysis)
- &emsp;[6.1 Transforming Non-Gaussian Features](#61-transforming-non-gaussian-features)
- &emsp;[6.2 Error Analysis and Ratio Features](#62-error-analysis-and-ratio-features)

---

## 1. Introduction to Anomaly Detection

### 1.1 Core Intuition and the Aircraft Engine Example

An **anomaly detection** algorithm learns from an unlabeled dataset of normal events to flag unusual or anomalous observations.

* **Scenario (Aircraft Engine Quality Assurance):**
  * After manufacturing $m$ aircraft engines, engineers measure features for each unit—for example, $x_1$ = heat generated and $x_2$ = vibration intensity.
  * Because defective engines are rare, the collected dataset $\{x^{(1)}, x^{(2)}, \dots, x^{(m)}\}$ consists predominantly of normal, functioning engines.
  * When a new engine $x_{\text{test}}$ rolls off the assembly line, the goal is to determine whether its feature signature resembles previously observed normal engines or deviates significantly, signaling a potential defect requiring manual inspection before deployment.

### 1.2 Density Estimation Framework

The most common approach to anomaly detection is **density estimation**:

1. **Model normal behavior:** Using the training set of $m$ normal examples, estimate the probability density function $p(x)$ across the feature space. Regions densely populated by normal training points receive high probability $p(x)$, while sparse outer regions receive low probability.
2. **Threshold test examples:** Given a new example $x_{\text{test}}$, compute $p(x_{\text{test}})$ and compare it against a small threshold parameter $\varepsilon$ (epsilon):
   * **Flag as anomaly ($y = 1$):** If $p(x_{\text{test}}) < \varepsilon$
   * **Classify as normal ($y = 0$):** If $p(x_{\text{test}}) \ge \varepsilon$

### 1.3 Commercial and Industrial Applications

* **Fraud Detection:**
  * Features $x^{(i)}$ capture user activity: login frequency, pages visited, transaction count, forum posts, or typing speed (characters per second).
  * **Typical workflow:** Rather than automatically banning flagged accounts, systems trigger step-up security verification (e.g., SMS/phone verification or CAPTCHA) or route unusual financial purchase patterns to a security analyst. Used to detect both fake accounts and financial fraud.
* **Manufacturing Quality Control:** Inspecting aircraft engines, printed circuit boards (PCBs), smartphones, and motors for subtle behavioral defects before shipping.
* **Data Center and Cluster Monitoring:** Tracking machine telemetry ($x_1$ = memory usage, $x_2$ = disk accesses/sec, $x_3$ = CPU load, $x_4$ = CPU-to-network-traffic ratio) to detect hardware/NIC failures or security breaches.
* **Telecommunications:** Monitoring cell towers for unusual operating signatures to dispatch technicians proactively.

---

## 2. The Gaussian (Normal) Distribution

### 2.1 Definition, Bell Curve, and Parameters

A continuous random variable $x$ following a **Gaussian distribution** (also called the **normal** or **bell-shaped distribution**) is parameterized by its **mean** $\mu$ (center) and **variance** $\sigma^2$ (spread, where $\sigma$ is the standard deviation):

$$x \sim \mathcal{N}(\mu, \sigma^2)$$

The probability density function is:

$$p(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi}\,\sigma} \exp\left( -\frac{(x - \mu)^2}{2\sigma^2} \right)$$

* **Interpretation:** Represents the limiting histogram shape as the number of samples approaches infinity with infinitesimally fine bins.
* **Area Normalization ($\int_{-\infty}^{\infty} p(x)\,dx = 1$):**
  * Decreasing $\sigma$ (e.g., $\sigma = 1 \rightarrow 0.5$, $\sigma^2 = 0.25$) makes the curve **narrower and taller**.
  * Increasing $\sigma$ (e.g., $\sigma = 2$, $\sigma^2 = 4$) makes the curve **wider and shorter**.
  * Changing $\mu$ shifts the center horizontally without altering width or height.

### 2.2 Parameter Estimation (Maximum Likelihood)

Given $m$ scalar training examples $\{x^{(1)}, x^{(2)}, \dots, x^{(m)}\}$, the Maximum Likelihood Estimates (MLE) for $\mu$ and $\sigma^2$ are:

$$\mu = \frac{1}{m} \sum_{i=1}^{m} x^{(i)}$$

$$\sigma^2 = \frac{1}{m} \sum_{i=1}^{m} \left(x^{(i)} - \mu\right)^2$$

*(Note: Using $\frac{1}{m-1}$ instead of $\frac{1}{m}$ for sample variance yields virtually identical results in anomaly detection practice.)*

[Back to TOC](#table-of-contents)

---

## 3. Multi-Feature Anomaly Detection Algorithm

### 3.1 Joint Density Model and Feature Independence

For feature vectors $x = \begin{bmatrix} x_1 & x_2 & \dots & x_n \end{bmatrix}^T \in \mathbb{R}^n$, we model the joint probability $p(x)$ as the product of the individual feature densities:

$$p(x) = p(x_1; \mu_1, \sigma_1^2) \times p(x_2; \mu_2, \sigma_2^2) \times \dots \times p(x_n; \mu_n, \sigma_n^2) = \prod_{j=1}^{n} p(x_j; \mu_j, \sigma_j^2)$$

* **Independence Assumption:** Multiplying marginal probabilities formally assumes statistical independence among features $x_1, \dots, x_n$. In practice, the algorithm performs reliably even when features are correlated.
* **Product Intuition:** If an engine has a $\frac{1}{10}$ chance of overheating and a $\frac{1}{20}$ chance of excessive vibration, the joint chance of both occurring simultaneously is $\frac{1}{10} \times \frac{1}{20} = \frac{1}{200}$. Even if **only one** feature $x_j$ takes an unusually large or small value, its tiny marginal probability $p(x_j)$ pulls the entire product $p(x)$ down below $\varepsilon$.

### 3.2 Step-by-Step Algorithm

1. **Feature Selection:** Choose $n$ features $x_j$ expected to take unusually large or small values during anomalous events.
2. **Parameter Fitting:** For each feature $j = 1, \dots, n$, estimate $\mu_j$ and $\sigma_j^2$ across the $m$ training examples:
   $$\mu_j = \frac{1}{m} \sum_{i=1}^{m} x_j^{(i)}, \qquad \sigma_j^2 = \frac{1}{m} \sum_{i=1}^{m} \left(x_j^{(i)} - \mu_j\right)^2$$
   *(Vectorized mean across all features simultaneously: $\vec{\mu} = \frac{1}{m}\sum_{i=1}^{m} x^{(i)}$.)*
3. **Inference:** Given a new example $x$, compute:
   $$p(x) = \prod_{j=1}^{n} \frac{1}{\sqrt{2\pi}\,\sigma_j} \exp\left( -\frac{(x_j - \mu_j)^2}{2\sigma_j^2} \right)$$
   Flag $x$ as an **anomaly** if $p(x) < \varepsilon$.

### 3.3 Worked 2D Numerical Example

Suppose a dataset with $n = 2$ features has fitted parameters $\mu_1 = 5, \sigma_1 = 2$ and $\mu_2 = 3, \sigma_2 = 1$, and threshold $\varepsilon = 0.02$:

* **Normal test point ($x_{\text{test1}}$ near center):**
  $$p(x_{\text{test1}}) \approx 0.04 \ge 0.02 \implies \text{Normal (not flagged)}$$
* **Outlier test point ($x_{\text{test2}} \approx [8,\; 0.5]^T$):**
  $$p(x_{\text{test2}}) = 0.0021 < 0.02 \implies \text{Anomaly (flagged)}$$

---

## 4. Developing and Evaluating an Anomaly Detection System

### 4.1 Real-Number Evaluation and Dataset Splits

Having a numeric evaluation metric (**real-number evaluation**) accelerates feature tuning and threshold selection. Even though training is unsupervised (fitting $p(x)$ on normal examples assumed $y = 0$), practical systems leverage a small set of known labeled anomalies ($y = 1$, typically $2$ to $50$ examples) to form **cross-validation (CV)** and **test** sets.

* **Example Split (10,000 normal engines + 20 flawed engines):**
  * **Training Set:** $6,000$ normal engines ($y = 0$). *(If a few unlabeled anomalies slip into the training set, Gaussian parameter estimates remain robust.)*
  * **Cross-Validation Set:** $2,000$ normal engines ($y = 0$) + $10$ flawed engines ($y = 1$). Used to tune $\varepsilon$ and select/engineer features $x_j$.
  * **Test Set:** $2,000$ normal engines ($y = 0$) + $10$ flawed engines ($y = 1$). Used strictly for final unbiased performance evaluation.

### 4.2 Alternative Split for Ultra-Scarce Anomalies

* When known anomalies are extremely scarce (e.g., only $2$ flawed engines total), omit the separate test set and allocate all known anomalies to the cross-validation set (e.g., $6,000$ normal in Train; $4,000$ normal + all anomalies in CV).
* **Trade-off:** Enables threshold and feature tuning when data is scarce, but increases the risk of overfitting $\varepsilon$ and feature choices to the CV set without an untouched holdout benchmark.

### 4.3 Evaluation Metrics for Skewed Distributions

Because positive examples ($y = 1$) are vastly outnumbered by negative examples ($y = 0$), raw classification accuracy is misleading. Instead, evaluate predictions ($\hat{y} = 1$ if $p(x) < \varepsilon$, else $0$) using:

* True Positive (TP), False Positive (FP), False Negative (FN), and True Negative (TN) rates
* **Precision**, **Recall**, and **$F_1$-Score**

[Back to TOC](#table-of-contents)

---

## 5. Anomaly Detection vs. Supervised Learning

### 5.1 Decision Framework

| Criterion | Anomaly Detection | Supervised Learning |
| :--- | :--- | :--- |
| **Positive Examples ($y = 1$)** | Very small count (typically $0$ to $20$ examples) | Larger count of labeled positive examples |
| **Negative Examples ($y = 0$)** | Large count used exclusively to model $p(x)$ | Large count used alongside positives to fit decision boundary |
| **Nature of Positive Class** | **Many diverse types of anomalies**; future anomalies may look completely unlike any previously observed example | **Consistent positive patterns**; future positive examples are expected to resemble training positives |
| **Core Modeling Strategy** | Models what *normal* looks like and flags any significant deviation | Learns discriminative boundary separating known positives from negatives |

### 5.2 Domain Comparison Matrix

| Use Case | Preferred Approach | Reasoning |
| :--- | :--- | :--- |
| **Financial Fraud (Novel Attacks)** | Anomaly Detection | Attackers constantly invent brand-new fraud schemes unseen in historical logs |
| **Known Fraud Patterns / Email Spam** | Supervised Learning | Spam emails and recurring fraud templates repeat similar characteristics over time |
| **Unseen Aircraft Engine Defects** | Anomaly Detection | Engines can fail in entirely new ways never previously encountered |
| **Known Manufacturing Defects** | Supervised Learning | Recurring defects (e.g., scratched smartphone covers) provide many consistent $y = 1$ examples |
| **Data Center Security / Hacking** | Anomaly Detection | Compromised servers exhibit novel, unpredictable behavioral deviations |
| **Weather Prediction / Known Diseases** | Supervised Learning | Fixed, recurring output classes (sunny/rainy/snow or known clinical diagnoses) |

[Back to TOC](#table-of-contents)

---

## 6. Feature Engineering and Error Analysis

Because anomaly detection learns without target labels $y$ to automatically down-weight irrelevant features, **manual feature selection and transformation are significantly more critical** than in supervised learning.

### 6.1 Transforming Non-Gaussian Features

Gaussian anomaly detection performs best when each feature $x_j$ roughly follows a symmetric bell-shaped distribution.

1. **Inspect Histograms:** Plot fine-grained histograms in Python (`plt.hist(x, bins=50)`).
2. **Apply Monotonic Transformations to Skewed Features:**
   * **Logarithmic transforms:**
     $$x \leftarrow \log(x) \quad \text{or} \quad x \leftarrow \log(x + c)$$
     *(Adding a small constant like $c = 0.001$ prevents $\log(0) = -\infty$ when zeros exist; larger values of $c$ apply a gentler transformation.)*
   * **Power / Root transforms:**
     $$x \leftarrow x^{1/2}, \qquad x \leftarrow x^{1/3}, \qquad x \leftarrow x^{0.4}$$
3. **Consistency Rule:** Always apply the **exact same transformation and constants** chosen on the training set to both the cross-validation and test sets.

### 6.2 Error Analysis and Ratio Features

When a model misses anomalies in the cross-validation set because $p(x)$ remains high ($p(x) \ge \varepsilon$) for both normal and anomalous examples:

1. **Inspect False Negatives:** Examine the specific CV anomalies that the algorithm failed to flag and identify what distinguishes them from normal records.
2. **Engineer New Discriminating Features:**
   * *Fraud example:* A fraudulent user makes a normal number of transactions ($x_1$), so $p(x_1)$ looks normal—until adding $x_2$ = **typing speed**, where the outlier stands far outside the normal distribution.
3. **Combine Existing Features into Ratios or Products:**
   * *Data center example:* A video-streaming server may legitimately have high CPU load with high network traffic, or low CPU load with low network traffic. A hacked or malfunctioning server exhibiting **high CPU load alongside very low network traffic** might appear normal on $x_3$ (CPU) and $x_4$ (traffic) individually, but stands out sharply using engineered combination features:
     $$x_5 = \frac{\text{CPU load}}{\text{network traffic}} \qquad \text{or} \qquad x_6 = \frac{(\text{CPU load})^2}{\text{network traffic}}$$


[Back to TOC](#table-of-contents)