# CIDIG

**Causality-Inspired Dynamic Influence Graph Learning for Cooperative Multi-Agent Reinforcement Learning**

![CIDIG framework showing local observations, dynamic influence estimation, graph-based policy learning, and deployment across team sizes](cidig_framework.png)

## Release Status

- [x] Static-target MPE navigation environment
- [x] Baseline implementations (MAPPO, InforMARL, QMIX, MATD3, DGN, and ACD-MARL)
- [x] Training and evaluation scripts for baselines
- [ ] Dynamic multi-UAV pursuit environment
- [ ] CIDIG implementation

We will release the full CIDIG implementation and the dynamic multi-UAV pursuit environment, including their training and evaluation configurations, upon publication of the paper.

## Installation

```bash
conda create -n cidig python=3.9 -y
conda activate cidig
python -m pip install -r requirements.txt
```

## Training

Choose a task and a method. Add `--dry-run` to inspect the command without starting training.

```bash
python train.py --method mappo --task static_7a3o --seed 0
python train.py --method informarl --task static_7a3o --seed 0
```

| Task | Agents and targets | Obstacles | Training steps |
| --- | --- | --- | --- |
| `static_7a3o` | 7 each | 3 | 5,000,000 |
| `static_10a3o` | 10 each | 3 | 5,000,000 |
| `static_10a5o` | 10 each | 5 | 5,000,000 |

Use `--steps` to override the budget. ACD-MARL collects an additional 20% of the policy training budget before fitting its causal model.

MAPPO and InforMARL use a learning rate of 0.0007 and 10 PPO epochs per rollout. QMIX and MATD3 normalize rewards.

### Local and global observations

MAPPO, QMIX and MATD3 use local observations by default. The local environment masks other agents and obstacles beyond a distance of 1.0. The global environment exposes all of these positions. Each agent observes its assigned target in both settings.

```bash
python train.py --method mappo --task static_7a3o --observation local
python train.py --method mappo --task static_7a3o --observation global
python train.py --method qmix --task static_7a3o --observation global
python train.py --method matd3 --task static_10a5o --observation global
```

Global runs use a separate experiment name ending in `_GLOBAL`. InforMARL, DGN and ACD-MARL use their native observation models. Select them with `informarl`, `dgn` or `acd`.

## Evaluation

Pass the run directory containing `models/` and the saved settings to restore the training environment, including the observation mode. Replace the example path with your own run directory.

```bash
python evaluate.py --method mappo --run-dir onpolicy/results/MPE/navigation_comm_masked/mappo/MAPPO/run1 --seed 0 --num-episodes 1000 --output-json eval.json
```

## Acknowledgements

**This project extensively references, reuses, and adapts code from [InforMARL](https://github.com/nsidn98/InforMARL) and [on-policy](https://github.com/marlbenchmark/on-policy), the official MAPPO implementation.** We thank their authors and contributors for the graph-based navigation framework and MAPPO training infrastructure on which CIDIG is built.

We also acknowledge [marlbenchmark/off-policy](https://github.com/marlbenchmark/off-policy), [pytorch_DGN](https://github.com/jiechuanjiang/pytorch_DGN), [ACD-MARL](https://github.com/rafaelmp2/causal-marl), and [OpenAI Multi-Agent Particle Environments](https://github.com/openai/multiagent-particle-envs). Please cite the original papers when using these methods.

## License

See [LICENSE](LICENSE) for licensing and source attribution.
