# Unsupervised Learning: K-Means Clustering

## Table of Contents
- [1. Course 3 Roadmap: Beyond Supervised Learning](#1-course-3-roadmap-beyond-supervised-learning)
- &emsp;[1.1 Weekly Curriculum Overview](#11-weekly-curriculum-overview)
- [2. Introduction to Clustering](#2-introduction-to-clustering)
- &emsp;[2.1 Supervised vs. Unsupervised Learning](#21-supervised-vs-unsupervised-learning)
- &emsp;[2.2 Real-World Applications](#22-real-world-applications)
- [3. The K-Means Clustering Algorithm](#3-the-k-means-clustering-algorithm)
- &emsp;[3.1 Core Intuition](#31-core-intuition)
- &emsp;[3.2 Formal Notation & Step-by-Step Algorithm](#32-formal-notation--step-by-step-algorithm)
- &emsp;[3.3 Handling Empty Clusters & Continuous Data](#33-handling-empty-clusters--continuous-data)
- [4. Optimization Objective (Distortion Cost Function)](#4-optimization-objective-distortion-cost-function)
- &emsp;[4.1 Mathematical Formulation](#41-mathematical-formulation)
- &emsp;[4.2 Why K-Means Is Guaranteed to Converge](#42-why-k-means-is-guaranteed-to-converge)
- [5. Initializing K-Means & Avoiding Local Optima](#5-initializing-k-means--avoiding-local-optima)
- &emsp;[5.1 Random Sample Initialization](#51-random-sample-initialization)
- &emsp;[5.2 Multiple Random Initializations](#52-multiple-random-initializations)
- [6. Choosing the Number of Clusters ($K$)](#6-choosing-the-number-of-clusters-k)
- &emsp;[6.1 The Elbow Method & Why Not to Minimize $J$ over $K$](#61-the-elbow-method--why-not-to-minimize-j-over-k)
- &emsp;[6.2 Evaluating $K$ by Downstream Business Trade-Offs](#62-evaluating-k-by-downstream-business-trade-offs)

---

## 1. Course 3 Roadmap: Beyond Supervised Learning

While earlier courses focused on **supervised learning** (learning mappings from labeled inputs $x$ to known target outputs $y$), this course introduces paradigms that uncover structure, model preferences, and optimize sequential actions without traditional labeled supervision.

### 1.1 Weekly Curriculum Overview

| Week | Paradigm / Topic | Core Objective | Key Applications |
| :--- | :--- | :--- | :--- |
| **Week 1** | **Unsupervised Learning** (Clustering & Anomaly Detection) | Discover hidden groupings or flag unusual patterns in unlabeled data $x$ | Market segmentation, genomics, astronomy, fraud/defect detection |
| **Week 2** | **Recommender Systems** | Predict user preferences and personalize item rankings | Online shopping, video streaming, online ad-tech targeting |
| **Week 3** | **Reinforcement Learning (RL)** | Learn sequential control policies via reward signals rather than labeled answers | Video game agents, robotics control, simulated **Moon Lander** lab |

* **Commercial vs. Academic Footprint:** Recommender systems generate billions of dollars in commercial value (including online ad systems) despite receiving comparatively less academic attention, whereas reinforcement learning is a rapidly advancing frontier with a smaller—but growing—number of commercial deployments today.

---

## 2. Introduction to Clustering

### 2.1 Supervised vs. Unsupervised Learning

* **Supervised Learning:**
  * Training set contains both input features and target labels: $\{(x^{(1)}, y^{(1)}), (x^{(2)}, y^{(2)}), \dots, (x^{(m)}, y^{(m)})\}$.
  * Goal: Fit a decision boundary or predictive function (e.g., logistic regression, neural networks) to predict the "right answer" $y$.
* **Unsupervised Learning:**
  * Training set contains **only** unlabeled input features: $\{x^{(1)}, x^{(2)}, \dots, x^{(m)}\}$ (no target labels $y$).
  * Goal: Discover interesting underlying structure in the data. **Clustering** looks for one specific type of structure—grouping similar data points together into cohesive **clusters**.

### 2.2 Real-World Applications

* **News Aggregation:** Automatically grouping related news articles covering the same story (e.g., stories about pandas).
* **Market & Learner Segmentation:** Grouping users by goals or behavior (e.g., segmenting DeepLearning.AI learners into skill builders, career developers, or professionals staying updated with AI).
* **Genomics & DNA Analysis:** Clustering individuals by gene expression profiles to identify groups exhibiting similar biological traits.
* **Astronomical Data Analysis:** Grouping celestial bodies in space to identify galaxies and coherent cosmic structures.

---

## 3. The K-Means Clustering Algorithm

### 3.1 Core Intuition

Given an unlabeled dataset of $m$ points and a target number of clusters $K$, K-means starts with random initial guesses for the cluster centers (**cluster centroids**) and repeatedly alternates between two steps until the clusters stabilize:

1. **Assign points to cluster centroids:** Inspect every point $x^{(i)}$ and associate it with whichever cluster centroid is closest.
2. **Move cluster centroids:** For each cluster, compute the average (mean) location of all points assigned to it and move the centroid to that mean.

As centroids shift, boundary points may switch cluster assignments on the next iteration. Once repeating both steps produces **no further changes** to point assignments or centroid positions, the algorithm has **converged**.

### 3.2 Formal Notation & Step-by-Step Algorithm

* $K$: Number of clusters to find.
* $x^{(i)} \in \mathbb{R}^n$: The $i$-th training example ($i = 1, \dots, m$).
* $\mu_1, \mu_2, \dots, \mu_K \in \mathbb{R}^n$: Cluster centroids, each having the exact same dimensionality $n$ as the input feature vectors.
* $c^{(i)} \in \{1, 2, \dots, K\}$: Index of the cluster centroid currently assigned to $x^{(i)}$.
* $\mu_{c^{(i)}}$: Location of the cluster centroid to which example $x^{(i)}$ has been assigned.

**Algorithm:**
1. **Initialize:** Randomly initialize $K$ cluster centroids $\mu_1, \mu_2, \dots, \mu_K$.
2. **Repeat until convergence:**
   * **Step 1 — Cluster Assignment:** For $i = 1$ to $m$, assign $x^{(i)}$ to the closest centroid by minimizing the squared Euclidean distance ($L_2$ norm):
     $$c^{(i)} := \arg\min_{k} \Vert{} x^{(i)} - \mu_k \Vert{}^2$$
     *(Minimizing squared distance yields the exact same nearest centroid as minimizing Euclidean distance $\Vert{}x^{(i)} - \mu_k\Vert{}$, while avoiding unnecessary square-root computations in code.)*
   * **Step 2 — Move Centroids:** For $k = 1$ to $K$, update $\mu_k$ to the element-wise mean of all training examples assigned to cluster $k$ (denoted $C_k$):
     $$\mu_k := \frac{1}{\vert{}C_k\vert{}} \sum_{i \in C_k} x^{(i)}$$
     *(For example, if cluster $1$ is assigned $x^{(1)}, x^{(5)}, x^{(6)}, x^{(10)}$, then $\mu_1 = \frac{1}{4}(x^{(1)} + x^{(5)} + x^{(6)} + x^{(10)})$.)*

### 3.3 Handling Empty Clusters & Continuous Data

* **Empty Cluster Corner Case ($\vert{}C_k\vert{} = 0$):**
  * If a cluster centroid receives zero assigned points, computing its average is undefined ($0/0$).
  * **Standard resolution:** Eliminate the empty cluster, leaving $K - 1$ clusters.
  * **Alternative resolution:** Randomly reinitialize that centroid if strictly $K$ clusters are required.
* **Non-Separated / Continuous Spectra:**
  * K-means produces useful groupings even when data lies on a continuous spectrum without distinct gaps. For example, clustering continuous customer height and weight measurements into $K = 3$ clusters yields representative centroids for sizing **Small, Medium, and Large T-shirts**.

---

## 4. Optimization Objective (Distortion Cost Function)

### 4.1 Mathematical Formulation

Unlike supervised algorithms optimized via gradient descent, K-means optimizes an explicit objective—called the **distortion cost function** $J$—through alternating minimization:

$$J\big(c^{(1)}, \dots, c^{(m)}, \mu_1, \dots, \mu_K\big) = \frac{1}{m} \sum_{i=1}^{m} \Vert{} x^{(i)} - \mu_{c^{(i)}} \Vert{}^2$$

$J$ measures the **average squared distance** between every training example $x^{(i)}$ and the cluster centroid $\mu_{c^{(i)}}$ to which it is currently assigned.

### 4.2 Why K-Means Is Guaranteed to Converge

Each step of K-means directly minimizes $J$ with respect to one set of variables while holding the other fixed:

1. **Cluster Assignment Step:** Holds $\mu_1, \dots, \mu_K$ fixed and updates $c^{(1)}, \dots, c^{(m)}$. Assigning each $x^{(i)}$ to its closest centroid minimizes $\Vert{}x^{(i)} - \mu_{c^{(i)}}\Vert{}^2$ for every term in the summation.
2. **Move Centroid Step:** Holds $c^{(1)}, \dots, c^{(m)}$ fixed and updates $\mu_1, \dots, \mu_K$. The arithmetic mean is the unique point that minimizes average squared distance to a set of points (e.g., for points at $1$ and $11$, placing the centroid at $2$ gives $\frac{1}{2}(1^2 + 9^2) = 41$, whereas moving it to the mean at $6$ gives $\frac{1}{2}(5^2 + 5^2) = 25$).

* **Convergence & Debugging Diagnostic:** Because $J$ must decrease or remain constant on every iteration, **K-means is guaranteed to converge**. If $J$ *ever increases*, there is a bug in the implementation. Training terminates once $J$ stops decreasing (or falls below a small convergence threshold).

---

## 5. Initializing K-Means & Avoiding Local Optima

### 5.1 Random Sample Initialization

* Always choose $K < m$ (choosing $K > m$ guarantees empty clusters).
* **Standard initialization procedure:** Randomly pick $K$ distinct training examples from the dataset and set $\mu_1, \dots, \mu_K$ equal to those $K$ examples.

### 5.2 Multiple Random Initializations

Because the distortion objective $J$ is non-convex, a single poor random initialization can trap K-means in a **suboptimal local minimum** with higher distortion.

To find a better global clustering, run K-means across **50 to 1,000 random initializations** (beyond ~1,000 runs, compute cost grows with diminishing returns):

> **For** $\text{trial} = 1$ **to** $100$:
> 1. Randomly pick $K$ training examples to initialize $\mu_1, \dots, \mu_K$
> 2. Run K-means to convergence $\rightarrow$ obtain $c^{(1)}, \dots, c^{(m)}$ and $\mu_1, \dots, \mu_K$
> 3. Compute distortion cost $J(c^{(1)}, \dots, c^{(m)}, \mu_1, \dots, \mu_K)$
>
> Select the clustering solution with the lowest distortion $J$.


---

## 6. Choosing the Number of Clusters ($K$)

Because unsupervised learning lacks ground-truth labels $y$, the "right" number of clusters $K$ is often inherently ambiguous (the same dataset can plausibly be interpreted as having 2, 3, or 4 clusters).

### 6.1 The Elbow Method & Why Not to Minimize $J$ over $K$

* **The Elbow Method:** Plot distortion $J$ as a function of $K$. If the curve bends sharply like an elbow (dropping rapidly up to $K$ and flattening afterward), choose that bend point.
  * *Limitation:* In practice, most real-world distortion curves decrease smoothly without a clear elbow, making the choice ambiguous.
* **Critical Pitfall — Never choose $K$ to minimize $J$:** Adding more clusters almost always reduces $J$ (reaching $J = 0$ when $K = m$). Choosing $K$ by minimizing $J$ will always select the largest possible $K$.

### 6.2 Evaluating $K$ by Downstream Business Trade-Offs

In practice, select $K$ based on how well the clusters serve their **downstream purpose**:

* **T-Shirt Sizing ($K = 3$ vs. $K = 5$):** $K = 3$ (S, M, L) minimizes manufacturing, inventory, and shipping costs, whereas $K = 5$ (XS, S, M, L, XL) improves customer fit at higher operational complexity.
* **Image Compression (Programming Lab):** Smaller $K$ yields greater storage compression with lower visual fidelity, whereas larger $K$ preserves finer color detail at a larger file size.