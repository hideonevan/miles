# Qwen3.8 AgentSpark M0 image candidate

Build from a regular Git checkout. No shared filesystem or model checkpoint is required for the build.
This is an unbuilt candidate: shell syntax and command dry-run have passed; dependency ABI and GPU validation are pending.

```bash
git clone --branch dev/Agentspark --single-branch https://github.com/hideonevan/miles.git
cd miles
# If your network requires a proxy, export HTTPS_PROXY/https_proxy or MILES_BUILD_PROXY first.
bash docker/build-agentspark-qwen38.sh tamiles:qwen38-m0-20260909
```

The wrapper uses Docker buildx with `--platform linux/amd64 --load`, selecting
`docker/Dockerfile.agentspark-qwen38`. The resulting image is loaded locally; it is not pushed.
Run with `--dry-run` before the image tag to inspect the command.
The wrapper creates an empty `wheels/` directory if absent; release assets are downloaded during the build.

A Docker/BuildKit host with access to Docker Hub, GitHub, PyPI and the dependency URLs is required.
Build arguments configure proxies for Dockerfile RUN steps. Configure the Docker daemon or BuildKit
proxy separately if the base image pull needs one. Allow roughly 150–200 GB of temporary build space
as an engineering budget, not a measured peak. No GPU job is started by the wrapper.

## Pinned inputs

See `agentspark-source-lock.json`: miles PR #2799 at `19d2d8705c7fcb3210c45aedc051605e6bb9ad44`
(including PR #2777), Megatron, SGLang, mbridge and FlashQLA source revisions, the SGLang base image digest,
and 13 release assets checked by `agentspark-wheels-cu130-x86.sha256`.
The recipe retains the upstream CUDA 13 TransformerEngine 2.17.0 wheels and B300 patches.
This is not a complete lock of transitive apt/pip dependencies.

The image installs the pinned upstream miles revision, rather than automatically baking every change
from the build checkout. Mount the development checkout at runtime for subsequent plugin development.
The verification script and source lock are copied into `/root/miles/docker/`.
Build records, including pip freeze and source HEADs, are saved under `/opt/tamiles-build/`.

## Verification

In the built image, run:

```bash
python3 /root/miles/docker/verify-agentspark-qwen38.py --repo /root/miles --output /tmp/m0-imports.json
```

The script checks source revisions, package discovery, imports, the Megatron HC interface and pip check.
It does not run training or explicitly allocate GPU tensors. GPU extension imports may require driver libraries.
Any import or pip-check failure returns `needs_review` and exit code 1.

Known upstream constraint conflict: the pinned FlashQLA metadata requires `apache-tvm-ffi==0.1.9`,
while the upstream SGLang/CUTLASS recipe overrides it to `0.1.11` at the end of the build.
This candidate retains that runtime combination and explicitly selects TileLang 0.1.9 as required by FlashQLA.
The conflict is reported, not silently exempted. CUDA validation must cover GDN forward/backward,
QSA/HC/PLE, TransformerEngine and at least two multimodal training updates.

The upstream 4-layer smoke report uses 8 B300 GPUs; the full-model recipe uses 32 GPUs with a different
topology. The reduced checkpoint also shrinks PLE, so shallow-model success does not establish full-model
memory requirements or throughput. See https://github.com/radixark/miles/pull/2799.
