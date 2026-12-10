# Use the `gpu` CLI with this workspace

[`anmho/gpu`](https://github.com/anmho/gpu) is a standalone Node.js/Commander helper around RunPod's official `runpodctl`. It manages a RunPod Pod and opens it with Cursor Remote SSH. The helper repository is currently private, so these install steps require GitHub access. If you do not have access, use the public Terraform path described in the [CUDA notebook](../notebooks/remote_cuda.ipynb) and [provider guide](remote-gpu-providers.md). The helper is separate from this notebook repo and the Terraform definitions; choose one provisioning path for a Pod.

Terraform remains the preferred path when you want the infrastructure described and reproduced from the [`anmho/terraform`](https://github.com/anmho/terraform) repo. Use `gpu` when you want the straightforward interactive `create`, `start`, `stop`, and `ssh` commands.

## One-time setup on the Mac

Requirements: Node.js 20+, `runpodctl`, GitHub CLI logged into the account that can read the private `anmho/gpu` repo, and Cursor's Remote SSH extension (`anysphere.remote-ssh`; see [Cursor notebook setup](../notebooks/README.md#one-time-cursor-setup)).

Install missing tools, then authenticate `runpodctl`:

```sh
brew install node
brew install runpod/runpodctl/runpodctl
runpodctl doctor
```

Skip either Homebrew install if the tool is already present. `runpodctl doctor` prompts for RunPod API and SSH setup; do not put credentials in a project or notebook. The official [`runpodctl` README](https://github.com/runpod/runpodctl#readme) has installation and authentication details.

If `gh` is missing, install it with `brew install gh` and sign in using `gh auth login` before continuing.

Clone and install the helper once:

```sh
gh auth status
gh auth setup-git
git clone https://github.com/anmho/gpu.git ~/Developer/gpu
cd ~/Developer/gpu
./install.sh
gpu --help
```

`gh auth setup-git` configures HTTPS Git operations to use the existing GitHub CLI login. When updating the helper later:

```sh
cd ~/Developer/gpu
git pull
./install.sh
```

## Create and connect

Create the default Pod. Check current RunPod compute and storage pricing before confirming; the helper does not show a price estimate or set an automatic stop timer:

```sh
gpu create
```

Review the prompt and confirm to create one secure-cloud RTX 3090 Pod. The helper requests a PyTorch/CUDA image, SSH on port 22, a 20 GB container disk, and a persistent 50 GB `/workspace` volume. It waits for SSH to become reachable and saves the Pod ID in `~/.config/gpu/config.json`. This preset may not be available in every region; use `gpu create --help` for the `--gpu` and `--cloud` options.

Then check its state and open it in Cursor:

```sh
gpu status
gpu ssh
```

`gpu ssh` gets the current SSH connection from RunPod, writes or refreshes a `runpod-<pod-id>` host block in `~/.ssh/config`, and asks Cursor to open the remote `/workspace` folder. It prints the RunPod command, the SSH configuration it writes, and the Cursor command it runs. If Cursor asks, accept the host key and identify the remote machine as Linux.

The remote Cursor window initially opens `/workspace`. In its integrated terminal, clone this public example and create its remote environment:

```sh
git clone https://github.com/anmho/cursor-notebook-workspace.git /workspace/cursor-notebook-workspace
cd /workspace/cursor-notebook-workspace
```

If `uv` is missing in the container, install it with Astral's [official installer](https://docs.astral.sh/uv/getting-started/installation/) and add `$HOME/.local/bin` to the current shell's `PATH`:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

Now sync and verify the remote PyTorch/CUDA environment:

```sh
uv sync
nvidia-smi
uv run python -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA build:", torch.version.cuda); print("CUDA available:", torch.cuda.is_available()); assert torch.cuda.is_available(); print("GPU:", torch.cuda.get_device_name(0))'
```

Next, use **File → Open Folder...** and open `/workspace/cursor-notebook-workspace`. Open `notebooks/remote_cuda.ipynb`. In the notebook's kernel picker choose **Select Another Kernel... → Python Environments...**, then choose the remote `.venv/bin/python`. `uv sync` creates the environment; Cursor starts the notebook kernel when you run a cell. No global kernelspec or separate Jupyter server is needed for Remote SSH. Click **Run All** to execute the workbook.

For a different project, push it to GitHub on the Mac, then clone that project into `/workspace` on the Pod and run `uv sync` there. For a private GitHub repo, create a project-scoped SSH deploy key on the Pod, add only its public key under that repo's **Settings → Deploy keys**, then clone using the SSH URL. The helper does not sync files or run Git.

## Stop and resume

The helper does not set an auto-stop timer. After committing and pushing remote changes, stop compute yourself:

```sh
gpu stop
```

The volume may still be billed while the Pod is stopped. Resume the same Pod later with:

```sh
gpu start
gpu status
gpu ssh
```

`gpu delete` requires typing the Pod ID and permanently removes the Pod and its attached `/workspace` volume. Commit or copy out anything needed before deleting. See [RunPod's storage billing notes](https://contact.runpod.io/hc/en-us/articles/57370686866707-Why-You-re-Still-Being-Charged-After-Stopping-Pods-and-Services).

## Workspace CUDA image note

The helper currently pins its PyTorch image to PyTorch 2.8 / CUDA 12.8.1, while this workspace's `uv.lock` selects PyTorch 2.11 with CUDA 13.0 on Linux. `uv sync` installs the locked project PyTorch build into `.venv`; the image still supplies system tools such as `nvcc`. The CUDA smoke test above is the check that matters for notebook execution. Before compiling CUDA extensions, compare `nvcc --version` with `torch.version.cuda`; if they differ, provision a matching image with the Terraform path or update the helper's image preset first.

## Command summary

```sh
gpu create       # Create and save the default Pod; asks before creating
gpu list         # List RunPod Pods
gpu status       # Show the saved Pod
gpu start        # Start it; asks before GPU billing resumes
gpu ssh          # Open remote /workspace in Cursor
gpu stop         # Stop GPU compute; storage may still be billed
gpu delete       # Type the Pod ID to remove the Pod and its volume
```

Pass a Pod ID to `status`, `start`, `stop`, `ssh`, or `delete` to target another Pod. The standalone [`gpu` README](https://github.com/anmho/gpu/blob/main/README.md) documents all options and implementation details.
