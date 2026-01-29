
```markdown
# Computational Statistics: Monte Carlo & Bootstrap in Burr Type XII Distribution

## 1. Business Problem
In fields like finance (income distribution), hydrology (flood levels), and reliability engineering (time-to-failure), data often exhibit "heavy tails" and extreme asymmetry. Traditional Gaussian models fail to capture these risks. The challenge lies in accurately estimating parameters for complex distributions like the **Burr Type XII** and quantifying the uncertainty of these estimates, especially when analytical solutions are intractable.

## 2. Context
This project explores two cornerstone computational methods:
* **Monte Carlo Simulation:** Used to evaluate the asymptotic properties and consistency of Maximum Likelihood Estimators (MLE) across varying sample sizes.
* **Bootstrap Resampling:** Applied to historical Brazilian Minimum Wage data to perform non-parametric inference, providing robust confidence intervals for the median in a right-skewed economic context.

## 3. Analysis Assumptions
To conduct this analysis, the following assumptions were made:
* **Stochastic Independence:** Observations in both simulated and real datasets are independent and identically distributed (i.i.d).
* **Regularity Conditions:** The Burr Type XII parameters ($c$ and $k$) are positive, and the likelihood function is differentiable for MLE convergence.
* **Median Centrality:** The median is assumed to be a more robust measure of central tendency than the mean for heavy-tailed distributions.

## 4. Solution Strategy
The strategy adopted followed a structured computational statistics approach:

| Step | Description |
| :--- | :--- |
| **Mathematical Modeling** | Defining the PDF/CDF of the Burr Type XII distribution and its log-likelihood function. |
| **Monte Carlo Simulation** | Generating $10,000$ replicas across 4 parameter scenarios and sample sizes ($n$) from 30 to 300. |
| **MLE Performance Evaluation** | Calculating Bias, Mean Squared Error (MSE), and 95% Confidence Interval Coverage. |
| **Bootstrap Implementation** | Performing $10,000$ resamples with replacement on real-world wage data. |
| **Real-world Application** | Fitting the Burr XII model to the Brazilian salary history and validating with density overlays. |



## 5. Key Insights
* **Estimator Consistency:** Monte Carlo results confirm that MLE bias and MSE for parameters $c$ and $k$ decrease significantly as $n$ exceeds 100.
* **High Efficiency:** Scenario 3 ($c=0.5, k=1.5$) showed the lowest MSE, suggesting high efficiency in specific tail configurations.
* **Wage Asymmetry:** The Brazilian minimum wage follows a heavy-tailed distribution ($\hat{c} \approx 2.97$, $\hat{k} \approx 0.056$), where the Bootstrap-estimated median provides a more stable indicator than the mean.

## 6. Technical Implementation (R Code)

### Monte Carlo Simulation Framework
The parameters were estimated by maximizing the log-likelihood function:
$$\ell(c,k) = n \log(ck) + (c-1) \sum_{i=1}^n \log x_i - (k+1) \sum_{i=1}^n \log(1 + x_i^c)$$

```r
# Simulation of Burr XII data
generate_burr <- function(n, c, k) {
  u <- runif(n)
  x <- ((1 - u)^(-1/k) - 1)^(1/c)
  return(x)
}

# MLE Estimation using maxLik
library(maxLik)
log_likelihood <- function(param, x) {
  c <- param[1]
  k <- param[2]
  n <- length(x)
  if (c <= 0 || k <= 0) return(NA)
  return(n*log(c*k) + (c-1)*sum(log(x)) - (k+1)*sum(log(1 + x^c)))
}

```

### Bootstrap Procedure

The median uncertainty was assessed through 10,000 resamples:

```r
# Bootstrap for Median
B <- 10000
boot_medians <- replicate(B, {
  resample <- sample(data_wage, replace = TRUE)
  # Fit parameters for each resample and calculate median
  fit <- maxLik(log_likelihood, start = c(c=2, k=1), x = resample)
  c_hat <- coef(fit)[1]
  k_hat <- coef(fit)[2]
  (2^(1/k_hat) - 1)^(1/c_hat)
})
quantile(boot_medians, probs = c(0.025, 0.975))

```

## 7. Business Results

As a result of this project, the suggested outcomes are:

* **Validated Pipeline:** A robust R implementation for fitting heavy-tailed models to skewed economic data.
* **Uncertainty Management:** Precise 95% Bootstrap CIs that allow for better wage growth and inflation forecasting.

## 8. Next Steps

* **Alternative Estimators:** Compare MLE against the Method of Moments.
* **Outlier Analysis:** Implement a Robust Bootstrap to evaluate parameter stability against economic shocks.
