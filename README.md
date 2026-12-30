# WrapSlurm

WrapSlurm previews, submits and monitors Slurm jobs.

[Python package](setup.py) · [Dependencies](requirements.txt) · [Tests](tests)

## Preview a job without a cluster

From this checkout, run the following with Python 3.8+ before installing
anything. `--offline` only previews the job. It skips cluster queries,
saved defaults and prompts. It creates no scripts or log directories.

```sh
python -m wrapslurm.job_runner --offline \
  --partition gpu --account demo --nodes 1 --cpus-per-task 4 \
  --memory 16G --gpus 2 --time 00:20:00 \
  python "my train.py" --data "tiny samples/train 01.csv"
```

Check that the summary shows `python 'my train.py' --data 'tiny samples/train 01.csv'`
and the script requests `#SBATCH --gres=gpu:2`. GPUs are per node.
The final `bash -lc` line has nested quotes to pass the entire command as
one argument. The two paths remain separate single arguments to Python.

The summary reports the requested GPUs per node and across all nodes. For example, `-N 2 -G 2` requests four GPUs in total. A preview does not reserve them.

Use `-G 0` for a CPU-only job. Nodes, tasks per node and CPUs per task
must each be at least 1. Invalid counts stop the command with exit code 2
before cluster queries or changes to saved defaults. The first line names
the option and the rejected value. Use `--help` for the full option list.

After installing this checkout, use `wr` in place of `python -m wrapslurm.job_runner`.
Put wrapper options before the command. To pass a trainer's own `--dry-run`
flag, use a delimiter, e.g. `wr --dry-run -- python train.py --dry-run`.

| Mode | Reads saved defaults | Queries missing cluster settings | Starts a job |
| --- | --- | --- | --- |
| `--offline` | No | No | No |
| `--dry-run` | Yes | If needed | No |
| Normal submission | Yes | If needed | Yes |

Both previews skip questions. Omitting the command or using `--interactive`
previews the [srun command](https://slurm.schedmd.com/srun.html).
A batch preview shows the [sbatch script](https://slurm.schedmd.com/sbatch.html).
Check local resource limits separately. Invalid or missing parameters return
a nonzero exit status.

---

## Features

- **Simplified Job Submission (`wr`)**:
  - Automatically detect optimal resources (nodes, partitions, CPUs, memory, GPUs) based on the cluster's configuration.
  - Friendly summaries before each run highlight auto-detected values and log locations.
  - Persist preferred defaults (e.g., partition, account, log directory) with `--save-defaults`.
  - Automatically use the partition's maximum runtime when no explicit `--time` is provided.
  - Support for interactive and non-interactive SLURM jobs, plus a convenient `--dry-run` preview mode.
  - Customizable SLURM settings like time, tasks per node, exclusions, job names, and output directories.

- **Log Monitoring (`wl`)**:
  - Watch real-time SLURM logs for specific job IDs or the latest job.
- **Job Cancellation (`wk`)**:
  - Quickly terminate jobs (optionally with a signal) using a friendly wrapper around `scancel`.

- **Queue Visualization (`wq`)**:
  - View and analyze job queues in a prettified table format with color-coded states.

- **Node Resource Querying (`wi`)**:
  - Display detailed SLURM node information, including memory, CPU, and GPU usage.

- **Help / Usage (`ws`)**:
  - Display a summary of all WrapSlurm commands and their usage.

---

## Installation

To use the offline preview with the installed commands, install this checkout.

```bash
python -m pip install .
```

### Post-Installation Notes

If the scripts `wr`, `wl`, `wq`, `wi`, and `wk` are installed in a directory not included in your system's `PATH` (e.g., `~/.local/bin`), you may need to update your `PATH` environment variable:

1. Add the following line to your shell configuration file (`~/.bashrc` or `~/.zshrc`):

   ```bash
   export PATH="$PATH:$HOME/.local/bin"
   ```

2. Reload your shell:

   ```bash
   source ~/.bashrc  # or source ~/.zshrc
   ```

---

## Usage

### 1. **Submit a Job (`wr`)**

#### Basic Usage:
Submit a script with auto-detected resources:

```bash
wr ./train_script.py --epochs 10
```
`wr` now shows a colorized summary of the resources that will be requested, including values auto-detected from `sinfo` and those loaded from saved defaults.

#### Specify Resources:
Submit a job with explicit resources:

```bash
wr --nodes 2 --partition gp4d --account ENT212162 --cpus-per-task 8 --memory 200G --gpus 4 ./train_script.py
```

You can also name the job, change where helper scripts are stored, or choose a custom log directory:

```bash
wr --job-name my-training --script-dir ./sbatch --report-dir ./logs python train.py
```

#### Interactive Mode:
Start an interactive session:

```bash
wr
```

Use `wr --interactive --nodes 2` to override the automatic detection while still launching an interactive shell.

#### Save Your Defaults:

You can persist frequently used settings (e.g., partition, account, log directory) so future runs pick them up automatically:

```bash
wr --save-defaults --partition gp4d --account ENT212162 --report-dir ./slurm-report
```

Defaults are stored in `~/.config/wrapslurm/defaults.json`. Running `wr --save-defaults` stores the provided flags and exits without submitting a job.

#### Full Help:
View all available options:

```bash
wr --help
```

#### Preview the Generated Script:

```bash
wr --dry-run python train.py
```

Dry runs print the exact `sbatch` script so you can review the environment setup before submitting.

---

### 2. **Monitor Logs (`wl`)**

`wl` streams SLURM output with `tail -n 20 -f` so you can follow job progress without the extra load from `watch`.

Logs are written to `./slurm-report/%j.out` and `./slurm-report/%j.err` by default.

#### Watch the Latest Log File:
```bash
wl
```

#### Watch Logs for a Specific Job ID:
```bash
wl --job-id 12345678
```

To inspect stderr instead, open `./slurm-report/12345678.err` with your preferred tool.

---

### 3. **Cancel a Job (`wk`)**

Send `scancel` commands without memorizing flags:

```bash
wk 12345678
```

Cancel multiple jobs in one go:

```bash
wk 12345678 12345679
```

Pass through additional options such as a signal or user scope:

```bash
wk 12345678 --signal SIGINT
wk --user alice 12345680
```

All options are forwarded to `scancel`, so you can combine them as needed.

---

### 4. **View Job Queue (`wq`)**

Display the job queue in a table format:

```bash
wq
```

#### Filter or split GPU vs. CPU-only jobs:

```bash
wq --gpu     # only jobs that request one or more GPUs
wq --cpu     # only CPU-only jobs (no GPUs)   (alias: --no-gpu)
wq --split   # GPU jobs and CPU-only jobs shown in two separate tables
```

Short flags `-g` (`--gpu`), `-c` (`--cpu`) and `-s` (`--split`) are also
supported. Run `wq --help` for the full list of options.

---

### 5. **Query Node Resources (`wi`)**

#### Basic Usage:
```bash
wi
```

#### Include Down or Drained Nodes:
```bash
wi --include-down
```

#### Show at least four GPU slots (graph is included by default):
```bash
wi --slots 4
```

---

## Example Workflow

1. Query available resources:
   ```bash
   wi
   ```

2. Submit a job:
   ```bash
   wr --account xxxxxx --time 2-00:00:00 ./train_script.py
   ```

3. Monitor job logs:
   ```bash
   wl
   ```

4. Check the queue:
   ```bash
   wq
   ```

---

## Development

### Cloning the Repository

```bash
git clone https://github.com/yourusername/wrapslurm.git
cd wrapslurm
```

### Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

### Run Tests

Execute unit tests:

```bash
pytest
```

---

## Contributing

We welcome contributions! Please follow these steps:

1. Fork the repository.
2. Create a feature branch:
   ```bash
   git checkout -b feature-name
   ```
3. Commit your changes:
   ```bash
   git commit -m "Add feature-name"
   ```
4. Push to your fork:
   ```bash
   git push origin feature-name
   ```
5. Submit a pull request.

---

## License

This project is licensed under the [MIT License](LICENSE).

---


## Acknowledgments

Special thanks to the SLURM community for making HPC resource management accessible to researchers worldwide.

---
