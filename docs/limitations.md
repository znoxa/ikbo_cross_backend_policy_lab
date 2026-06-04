# Limitations

## Synthetic cost model

The repository uses synthetic cost formulas. This makes the experiment lightweight and reproducible on a laptop, but the numbers should not be interpreted as measured performance on real GPUs, custom accelerators, or CPUs.

## Simplified backend abstractions

The backend profiles use a small number of parameters. Real hardware behavior depends on many additional details, including memory hierarchy, cache policy, compiler optimizations, tensor layout, vectorization, kernel launch behavior, and runtime scheduling.

## No real recommendation model

The prototype focuses on execution strategy selection, not recommendation quality. It does not train a ranking model or evaluate user engagement metrics.

## No production kernel implementation

The project does not include CUDA, Triton, CuTeDSL, CK, or low-level accelerator kernels. It is intended as a policy and methodology prototype that could guide later kernel-level implementation.

## Proxy energy metric

The energy value is a proxy derived from latency and memory movement. It is useful for comparing simulated policies inside this project, but it is not a measured power or energy result.

## Future validation required

A stronger follow-up would collect real microbenchmark traces for each execution strategy and backend, then train and evaluate the policy on measured latency and memory data.
