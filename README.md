# Deep Learning for Dynamic Economic Models

[![Windows](https://github.com/floswald/DeepCompEcon-labs/actions/workflows/windows.yml/badge.svg?branch=main)](https://github.com/floswald/DeepCompEcon-labs/actions/workflows/windows.yml)
[![Mac](https://github.com/floswald/DeepCompEcon-labs/actions/workflows/mac.yml/badge.svg?branch=main)](https://github.com/floswald/DeepCompEcon-labs/actions/workflows/mac.yml)
[![Linux](https://github.com/floswald/DeepCompEcon-labs/actions/workflows/linux.yml/badge.svg?branch=main)](https://github.com/floswald/DeepCompEcon-labs/actions/workflows/linux.yml)

Florian Oswald

Everything you need for the course is here: the [syllabus](Syllabus.pdf), the slides, the labs, and
the Julia code of Sessions 1 and 2.

| Session | Slides | Lab |
|---|---|---|
| 1. What Is Deep Learning? | [PDF](slides/session1.pdf) | `labs/lab1_digits.py`, at home before Session 2 |
| 2. From Grids to Neural Networks | [PDF](slides/session2.pdf) | `labs/lab2_genz.py` |
| 3. Training Networks to Solve Models | [PDF](slides/session3.pdf) | `labs/lab3_brock_mirman.py` |
| 4. The Equilibrium Loop | [PDF](slides/session4.pdf) | `labs/lab4_equilibrium_loop.py` |
| 5. Many Cohorts and Borrowing Constraints | [PDF](slides/session5.pdf) | `labs/lab5_olg.py`, `labs/lab5b_borrowing.py` |

**To download everything,** use the green button *Code*, then *Download ZIP*. Or clone the
repository, if you know git: then you get updates with `git pull`.

## Install

**Python** is for the labs: everybody needs it. **Julia** is for the code of Session 1 and
for the grid solver of Session 2.

### Python

You do not need an existing Python or a GPU. [uv](https://docs.astral.sh/uv/) installs Python and all
packages in the right versions.

**Which computers work?** Windows 10 or 11 (Intel or AMD), a Mac with an Apple chip and macOS 14 or
newer, or Linux. PyTorch no longer supports **Macs with an Intel chip**, and has no version here for
**Windows on ARM**. If you have one of these, tell me before Session 2.

1. Install uv.
   - Windows, in PowerShell:
     `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
   - Mac or Linux, in a terminal: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. **Open a new terminal**, so that it finds uv.
3. Clone or download this repository, see above. Unpack the ZIP file.
4. In the folder of the course, run

```bash
uv sync
uv run python check_install.py
```

The first command downloads PyTorch. On Linux this is large, because it includes the GPU libraries.
The second should end with **"You are ready."** If not, send me everything it prints.

### Julia

1. Install Julia.
   - Windows, in PowerShell: `winget install --name Julia --id 9NJNWW8PVKMN -e -s msstore`
   - Mac or Linux, in a terminal: `curl -fsSL https://install.julialang.org | sh`

   If this does not work, see [julialang.org/downloads](https://julialang.org/downloads/). If you have
   Julia already, you need version 1.12 or newer: `juliaup update`.
2. **Open a new terminal**, so that it finds Julia.
3. In the folder of the course, run

```bash
julia julia/check_install.jl
```

This installs the packages, and solves a small model. It should end with **"Julia is
ready."** As an editor, I recommend [VS Code](https://code.visualstudio.com) with the
[Julia extension](https://www.julia-vscode.org).

## Open a lab

```bash
uv run marimo edit labs/lab1_digits.py
```

The lab opens in your browser. The labs are [marimo](https://marimo.io) notebooks: when you change a
cell, all cells that depend on it run again, as in Pluto. To stop, press `Ctrl+C` in the terminal.

In each lab you write one function, and the lab checks it. The solution is hidden in the lab: try
first.

## Run the Julia code of Session 1

`julia/session1_digits.jl` has the code from the slides: the digits, gradient descent, automatic
differentiation and the hidden layer. Open the course folder in VS Code, open the file, and go through
it with `Shift+Enter`: you see each result. The plots are only in the slides. To run all of it at once:

```bash
julia julia/session1_digits.jl
```

## Use the grid solver

`julia/example.jl` solves the economy with four cohorts from the Session 2 slides. It takes about half
a minute:

```bash
julia julia/example.jl
```

Start from this file if you want to change the model. The solver itself is in `julia/src`.

## If something goes wrong

- **`uv` is not found:** open a new terminal. On Windows, sign out and in again if that is not enough.
- **Windows, an error about a DLL when loading torch:** install the
  [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe), and try again.
- **"No solution found" or "no wheel" for torch:** your computer is probably one of those that do not
  work, see above.
- **I updated the course files:** commit your own work first, then `git pull`. If you downloaded the ZIP,
  download it again into a new folder.

## License

[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Parts of the Session 1 slides
come from Asvin Goel's [machine learning course](https://github.com/rajgoel/course-machine-learning),
under the [MIT license](LICENSE-Goel.txt).
