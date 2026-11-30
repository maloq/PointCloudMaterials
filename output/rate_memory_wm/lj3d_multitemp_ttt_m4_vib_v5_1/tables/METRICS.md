# Rate-Memory World Model Metrics

| Column | Definition |
| --- | --- |
| `rate_bits_per_node` | Bottleneck information rate per grid node in bits ($D_{\mathrm{KL}}/\ln 2$ for VIB; empirical code Shannon entropy $H(Z)$ for FSQ/RFSQ). |
| `delta_i_comm_all_bits` | Frozen-probe committor mutual-information gain $(\mathcal{L}_{\mathrm{CE}}(\bar p_B, \hat p_B) - \mathcal{L}_{\mathrm{CE}}(\hat q(z_t), \hat p_B))/\ln 2$ on all `test` anchors [bits]. |
| `delta_i_comm_pre_bits` | Pre-nucleation committor information gain evaluated strictly on liquid `test` anchors ($n_{\mathrm{core}} \le n_{\mathrm{cut}}$) [bits]. |
| `memory_recovered_info_bits` | Lozano-Duran memory ladder increment $\max(0, I(Z_{t-L:t}; B) - I(Z_t; B))$ [bits]. |
| `n_core_r2`, `n_pre_r2`, `dp_r2` | Out-of-sample $R^2$ on `test` from frozen `train`-fitted readouts for core mass, prestructured shell mass, and dynamic propensity $DP$. |
| `latent_shooting_r2` | Out-of-sample $R^2$ of committor estimated via autonomous stochastic `NeuralGLE` rollouts from $z_0$ without atomistic MD. |
| `transition_path_w2` | 2D empirical Wasserstein-2 distance between autonomous World Model and ground-truth MD pathways in $(\hat n_{\mathrm{core}}, \hat n_{\mathrm{pre}})$. |
| `chapman_kolmogorov_error` | Root-mean-square latent semigroup consistency discrepancy between direct $2\tau$ and chained $\tau + \tau$ rollouts. |
| `memory_kernel_norm` | $L_2$ norm $\|K_\theta\|_{L_2}$ of learned Mori-Zwanzig / Prony-S4D memory couplings. |
