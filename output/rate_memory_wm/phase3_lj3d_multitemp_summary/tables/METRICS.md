# Phase 3 Multi-Temperature 3D LJ Rate-Memory-Closure Metrics

- `rate_bits_per_node`: Bottleneck rate $R$ in bits/node ($D_{\mathrm{KL}}/\ln 2$ for VIB, empirical Shannon entropy $H(Z)$ for RFSQ).
- `delta_i_comm_all_bits` / `delta_i_comm_pre_bits`: Held-out committor mutual information gain on all / crystal-free ($n_{\mathrm{core}}\le 5$) `test` anchors [bits].
- `n_core_r2`, `n_pre_r2`, `dp_r2`: Frozen `train`-fitted probe $R^2$ on `test` anchors.
- `latent_shooting_r2`: Autonomous generative shooting committor $R^2$ calibrated strictly on `train` rollout endpoints.
- `transition_path_w2`: Empirical 2D Wasserstein-2 path distance in $(n_{\mathrm{core}}, n_{\mathrm{pre}})$.
- `memory_kernel_norm`: Learned Mori-Zwanzig / Prony-S4D kernel $L_2$ norm $\|K_\theta\|_{L_2}$.
