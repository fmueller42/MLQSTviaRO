# Reproducing the Paper Figures

## Requirements

- [juliaup](https://github.com/JuliaLang/juliaup), the Julia version manager
- Julia **1.13.3**

## Setup

1. Install juliaup:

   ```bash
   # Linux / macOS
   curl -fsSL https://install.julialang.org | sh
   ```

   On Windows, install it from the Microsoft Store or with `winget install julia -s msstore`.

2. Install Julia 1.13.3 and set it as the default:

   ```bash
   juliaup add 1.13.3
   juliaup default 1.13.3
   ```

## Usage

| Figure          | Command               |
|-----------------|-----------------------|
| Benchmark       | `./run_benchmark.sh`  |
| Tikhonov plot   | `./run_tikhonov.sh`   |

```bash
# Benchmark figures
./run_benchmark.sh

# Tikhonov plot
./run_tikhonov.sh
```

> **Note:** If the scripts aren't executable, run `chmod +x run_benchmark.sh run_tikhonov.sh` first.

## Citation

If you use this software in academic work, please cite:

> F. Müller et al.,
> *Maximum-Likelihood Quantum State Tomography via Riemannian Optimization*.

A BibTeX entry and DOI will be added upon publication.

## License

This project is released under the MIT License. You are free to use, modify, and distribute the code, provided that the original copyright notice and license text are retained.

If you use this software in academic work, please cite the accompanying paper.
