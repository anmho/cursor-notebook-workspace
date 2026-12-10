# Notebook runbooks

This folder contains three complete workflows. They share the same project dependency files but have different execution locations:

| Notebook | Kernel/function location | Use it for |
| --- | --- | --- |
| local_pytorch.ipynb | Mac .venv kernel | Learning, MPS, CPU |
| remote_cuda.ipynb | Remote Linux .venv kernel | CUDA, Triton, nvcc, profiling |
| modal_functions.ipynb | Local kernel; remote function container | Discrete remote GPU calls |

## One-time Cursor setup

Install these Cursor extensions:

- Python (ms-python.python)
- Jupyter (ms-toolsai.jupyter)
- Ruff (charliermarsh.ruff)
- Remote - SSH (anysphere.remote-ssh)

Open the project:

```bash
cd ~/Developer/cursor-notebook-workspace
uv sync
cursor -r .
```

![Cursor notebook kernel picker flow](../docs/images/cursor-kernel-picker-flow.svg)

The hermetic kernel flow is:

```text
current kernel name / Select Kernel
  -> Select Another Kernel...
  -> Python Environments...
  -> .venv/bin/python
```

The kernel starts automatically when you run the first code cell. There is no separate kernel-start command in the normal Cursor workflow. Confirm startup when the toolbar shows the selected environment, the cell receives an execution number such as [1], and the first output prints sys.executable inside .venv.

Do not use the Command Palette's Jupyter: Manage Access To Jupyter Kernels; it manages extension access and is not the notebook kernel picker.

## macOS keyboard controls

Cursor currently labels the notebook commands as follows:

| Action | Key |
| --- | --- |
| Execute the current cell | `Control+Enter` (`⌃⏎`) |
| Add a code cell | `Command+Enter` (`⌘⏎`) |
| Run every cell | Click `Run All` in the notebook toolbar |
| Restart the kernel | Click `Restart` in the notebook toolbar |

Important: `Command+Enter` is not the run-cell shortcut here; it adds a code cell. Use `Control+Enter` to execute the selected cell.

If Cursor prints `pydevd warning: Computing repr ... was slow`, the cell may still have completed successfully. That is debugger variable inspection timing, not a PyTorch failure. These smoke-test notebooks use small tensors to avoid unnecessary debugger inspection overhead.

## Local PyTorch: local_pytorch.ipynb

### Setup

```bash
cd ~/Developer/cursor-notebook-workspace
uv sync
cursor -r .
```

### Run

1. Open local_pytorch.ipynb from the Explorer.
2. Select the project .venv/bin/python using the kernel flow above.
3. Click Run All.

The first cell starts the local Python kernel and verifies its executable, Python version, PyTorch version, and device. The remaining cells test matrix multiplication, autograd, and inline plotting.

### Stop

Use the notebook Restart menu to replace the running process and reset Python state. Close Cursor or explicitly shut down the kernel to end it. Saved notebook outputs remain in the .ipynb; variables in memory do not.

## Remote SSH + CUDA: remote_cuda.ipynb

RunPod is the Terraform-backed default. For the provider alternatives and
their different lifecycle models, see
[`docs/remote-gpu-providers.md`](../docs/remote-gpu-providers.md).

### Requirements

- A Linux host with an NVIDIA GPU.
- SSH access from the Mac.
- An NVIDIA driver and a working nvidia-smi command.
- uv installed on the remote host.
- A remote checkout of this repository.

### Empty folder and CLI provisioning

Create a new project on the Mac first:

```bash
mkdir -p ~/Developer/my-remote-ml-project
cd ~/Developer/my-remote-ml-project
uv init --python 3.12
uv add torch numpy matplotlib
uv add --dev jupyter ipykernel pytest ruff
mkdir -p notebooks tests
uv sync
git init
git add .
git commit -m "Initialize notebook project"
cursor -r .
```

Push it before cloning it on the remote host:

```bash
git remote add origin YOUR_REPOSITORY_URL
git push -u origin main
```

### Provision the GPU box with Terraform (preferred)

Use the existing [`anmho/terraform`](https://github.com/anmho/terraform)
repository. The `projects/cursor-gpu` root is the infrastructure definition
for this notebook workflow; it creates one disposable RunPod NVIDIA Pod with
SSH and outputs its Pod ID. `runpodctl ssh info POD_ID` prints the current
host, port, username, and SSH key path. Terraform also exposes
`ssh_direct_host`, `ssh_direct_port`, and `ssh_direct_username` outputs.
The Terraform root's instructions are also in its
[`README.md`](https://github.com/anmho/terraform/tree/main/projects/cursor-gpu).

Install RunPod's CLI if needed with `brew install runpod/runpodctl/runpodctl`,
then clone the Terraform repository and configure credentials:

```bash
git clone https://github.com/anmho/terraform.git ~/Developer/terraform
cd ~/Developer/terraform
read -s "RUNPOD_API_KEY?RunPod API key (input hidden): "; echo
export RUNPOD_API_KEY
gcloud auth application-default login
runpodctl doctor
terraform -chdir=projects/cursor-gpu init -reconfigure -backend-config=backend.gcs.hcl
terraform -chdir=projects/cursor-gpu plan
terraform -chdir=projects/cursor-gpu apply
terraform -chdir=projects/cursor-gpu output
```

Before the first apply, run `runpodctl doctor` to set up RunPod API access and
register the SSH key that Cursor will use. Terraform does not manage the
account-wide SSH-key set. Copy `ssh_direct_host`, `ssh_direct_port`, and
`ssh_direct_username` from the Terraform outputs into the `gpu-box` SSH entry
below. The direct command is the one to use with Cursor; the proxy command is
for interactive shell access. If the direct outputs are `null`, wait for
RunPod to publish the SSH mapping and run `terraform apply` again. The optional
`gpu ssh POD_ID` command configures SSH and opens Cursor directly. When
finished, destroy the Pod and its container disk with:

```bash
terraform -chdir=projects/cursor-gpu destroy
```

### Interactive CLI alternative

For a simpler one-Pod lifecycle, use the separate Commander helper:
[`docs/gpu-cli.md`](../docs/gpu-cli.md). It provides `gpu create`, `gpu start`,
`gpu stop`, `gpu delete`, `gpu status`, and `gpu ssh` while printing the
underlying `runpodctl` and Cursor commands. Terraform remains the preferred
infrastructure-as-code path.

### Manual UI fallback

This notebook does not create the provider instance. Before opening Cursor,
manually create a Linux GPU instance/Pod in RunPod, Vast, or another provider:

1. Choose an NVIDIA GPU and a PyTorch/CUDA Linux image.
2. Enable direct SSH and a public IP or reachable SSH endpoint.
3. Add the Mac public key from `~/.ssh/id_ed25519.pub`; never upload the private
   key.
4. Attach persistent storage for checkpoints or datasets if needed.
5. Configure an automatic stop/termination limit.
6. Copy the actual SSH host, port, username, and instance status from the
   provider's connection panel.

For a RunPod Pod, use SSH enabled with port `22/tcp` exposed and a public IP
when direct SSH is required. The connection panel or Pod details provide the
real host and port.

Add the host locally:

```sshconfig
Host gpu-box
    HostName YOUR_GPU_HOST
    User YOUR_REMOTE_USER
    IdentityFile ~/.ssh/id_ed25519
```

Test it:

```bash
ssh gpu-box
nvidia-smi
```

### Prepare the remote checkout

Run on the remote host:

```bash
cd ~/Developer
git clone YOUR_REPOSITORY_URL my-remote-ml-project
cd ~/Developer/my-remote-ml-project
uv sync
nvidia-smi
uv run python -c "import torch; available = torch.cuda.is_available(); print({'cuda': available, 'device': torch.cuda.get_device_name(0) if available else None})"
```

There is no automatic file synchronization. Cursor opens and edits the remote checkout directly.

### Run in Cursor

1. Run Remote-SSH: Connect to Host....
2. Choose gpu-box.
3. Open the remote cursor-notebook-workspace folder.
4. Open remote_cuda.ipynb.
5. Select the remote .venv/bin/python using Select Another Kernel... -> Python Environments....
6. Click Run All.

The first cell starts the remote kernel and requires CUDA. The notebook intentionally fails instead of falling back to CPU or MPS.

### Stop and release resources

Commit or push code, close the notebook, disconnect Remote SSH, and stop or terminate the GPU instance with its provider. Closing Cursor alone does not stop a rented machine.

## Modal function calling: modal_functions.ipynb

### Setup

```bash
cd ~/Developer/cursor-notebook-workspace
uv sync --extra remote
uv run modal setup
```

Authentication is stored outside this repository. Never commit Modal credentials.

### Run

1. Keep Cursor connected to the local cursor-notebook-workspace folder.
2. Open modal_functions.ipynb.
3. Select the local .venv/bin/python using the kernel flow above.
4. Run the first cell: this starts the local notebook kernel and loads Modal.
5. Run the second cell: this defines the remote GPU function locally.
6. Run the final cell: this calls the function on a Modal T4 GPU.

The final call is billable. It returns the remote CUDA device, GPU name, and result shape. Modal handles the remote container lifecycle; there is no persistent remote notebook kernel to shut down.

## Kernel versus server versus function

- A notebook kernel is a running Python process holding cell state in memory.
- A Jupyter server manages notebook connections and starts kernels.
- Cursor normally starts both pieces as needed.
- A Modal function call is a separate remote execution; it is not the same as a persistent notebook kernel.

## Checks

```bash
cd ~/Developer/cursor-notebook-workspace
uv run pytest
uv run ruff check .
uv run ruff format --check .
```
