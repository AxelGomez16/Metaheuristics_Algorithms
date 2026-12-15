# Metaheuristics Algorithms

Implementations and examples of metaheuristic optimization algorithms.

Run the commands below from the root of this repository. Choose **one** setup
method; you do not need to use all three.

## Windows setup script

Open Command Prompt or Anaconda Prompt and run:

```bat
setup_environment.bat
```

Choose **M** for micromamba, **C** for Anaconda/conda, or **P** for a Python
virtual environment. The selected tool must already be installed and available
on `PATH`; use Anaconda Prompt if `conda` is not available in Command Prompt.

Micromamba and conda create an environment named `ma_venv` and install Python
3.12 into it. The Python option requires an existing Python 3.12 installation
and creates `.venv` in this repository. The script installs the requirements
and the project for all three options. If setup fails, inspect any partially
created environment before retrying. The script does not overwrite an existing
`.venv`.

## Manual setup with micromamba (Windows or Linux)

Install [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html)
and run:

```shell
micromamba create -f ma_venv.yml
micromamba run -n ma_venv python -m pip install -r requirements.txt
micromamba run -n ma_venv python -m pip install -e .
```

Micromamba downloads Python 3.12 into the environment; it does not need to be
installed system-wide. Use `micromamba run -n ma_venv python ...` to run a
Python command in the environment without activating it. Alternatively, after
initializing your shell for micromamba, run `micromamba activate ma_venv`.

## Manual setup with Anaconda/conda (Windows or Linux)

Install [Anaconda or Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/main)
and run:

```shell
conda env create -f ma_venv.yml
conda run -n ma_venv python -m pip install -r requirements.txt
conda run -n ma_venv python -m pip install -e .
```

Use `conda run -n ma_venv python ...` to run a command in the environment, or
activate it with `conda activate ma_venv` after initializing your shell.

## Manual setup with Python and pip

Install Python 3.12, then create and activate a virtual environment.

Windows Command Prompt:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

Linux:

```shell
python3.12 -m venv .venv
source .venv/bin/activate
```

Then install the dependencies and the project:

```shell
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Run an example

With the environment activated:

```shell
python -m scripts.examples.metaheuristics_algorithms.bioinspired.run_grey_wolf_optimizer
```

The example displays plots, so it needs a graphical environment. Without
activation, prefix the command with `micromamba run -n ma_venv` or
`conda run -n ma_venv` as appropriate.

## Dependencies

`ma_venv.yml` specifies Python 3.12 and pip. `requirements.txt` pins the direct
Python dependencies to the versions from the original environment; transitive
dependencies are not locked. The same requirements file works on Windows and
Linux: pip installs `pywin32` only on Windows.
