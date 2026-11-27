# Phase 1 Spontaneous Pure-Melt Nucleus-Birth QC Metrics

- `seeded`: Always `False` (100% pure high-T melt initialization at $T^*=6.0$, zero crystal seeds).
- `n_prebirth_ncore_le_5`: Crystal-free liquid anchors strictly satisfying $n_{\mathrm{core}}(0) \le 5$.
- `n_prebirth_transition_015_085`: Crystal-free liquid anchors ($n_{\mathrm{core}}(0) \le 5$) with $0.15 \le \hat{p}_{\mathrm{birth}} \le 0.85$.
- `prebirth_npre_pcomm_corr`: Pearson correlation between $n_{\mathrm{pre}}(0)$ and $\hat{p}_{\mathrm{birth}}$ strictly inside $n_{\mathrm{core}}(0) \le 5$.
