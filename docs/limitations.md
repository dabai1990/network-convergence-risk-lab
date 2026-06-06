# Limitations and Future Work

## Limitations

This repository is a research prototype. Its main limitations are:

1. **Synthetic data**: The scenarios are generated from transparent assumptions rather than measured production incidents.
2. **Simplified convergence model**: The convergence-time equation approximates routing stress factors but does not emulate a complete routing protocol stack.
3. **No packet-level simulation**: The prototype does not model packet drops, queues, retransmissions, or transport-layer behavior.
4. **No vendor-specific behavior**: The code does not represent any particular router, operating system, ASIC, or control-plane implementation.
5. **No closed-loop controller**: The model predicts risk but does not automatically reconfigure a network.
6. **Limited topology family**: The default implementation focuses on leaf-spine fabrics and does not cover arbitrary WAN or campus topologies.
7. **Interpretability scope**: Feature importance gives useful insight but is not a causal explanation of network behavior.

## Future work

Several extensions would make the prototype stronger:

- validate against lab-testbed measurements;
- add public topology traces where available;
- include protocol-specific models for BGP, OSPF, or segment routing;
- model correlated regional failures and maintenance windows;
- compare additional methods such as gradient boosting, calibrated risk models, or reinforcement-learning policies;
- add scenario search to identify worst-case convergence stress;
- integrate uncertainty estimates for operational decision support;
- extend from risk prediction to adaptive routing mitigation recommendations.
