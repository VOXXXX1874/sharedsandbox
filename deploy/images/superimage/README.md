# 非 Blackwell Superimage 构建指南


本指南整理自原研究仓库的 `BUILD_SUPERIMAGE_ON_MACOS.md`，路径已适配本课程项目。
**当前 HPC 无法完成执行镜像的软件编译与安装；请到支持构建的 Linux 节点或 PC/macOS 上执行本镜像的构建步骤。**
运行 SIF 不需要构建时的特权，不能据此推断当前 HPC 支持构建。

本目录定义用于非 Blackwell GPU：CUDA 12.4、PyTorch 2.5.1、torchvision 0.20.1。
Blackwell GPU 请使用 `blackwell/README.md` 的 CUDA 12.8 定义，不要使用本目录定义。
已有可用 SIF 时直接链接即可；没有构建机器时，作者提供的执行镜像及 vLLM 下载链接见根目录 README。
下载后按文件名确认镜像版本与目标 GPU 架构，不要仅凭下载链接顺序选择。

## 支持构建的 Linux 机器

从仓库根目录执行，需有可用的 Apptainer fakeroot 或 root 权限；构建机器不需要 GPU：

```bash
mkdir -p build/superimage
cd deploy/images/superimage
apptainer build --fakeroot ../../../build/superimage/execution-cu124.sif apptainer.def
cd ../../..
```

有 root 权限时可以改用 `sudo apptainer build`（去掉 `--fakeroot`）。完成后将 SIF 传回 HPC，
链接为 `assets/execution.sif`。下面保留 macOS / 特权 Docker 路线的完整步骤。

本文说明如何在安装了 Docker Desktop 的 macOS 机器上，使用仓库现有的
`deploy/images/superimage/apptainer.def` 构建供 Linux 集群上的 Singularity 使用的 `.sif` 文件。

## 结论和边界

- macOS 不能原生运行 Apptainer/Singularity；这里实际是在 Docker Desktop 的 Linux VM
  中运行 Apptainer builder。
- 最终产物必须是 Linux 镜像，而不是 macOS 镜像。
- 当前目标集群是 `x86_64`，所以即使构建机器是 Apple Silicon，也必须指定
  `linux/amd64`。
- Apptainer 与 Singularity CE 都使用 SIF。由 Apptainer 构建的 `.sif` 通常可以直接由
  Singularity CE 运行。
- 构建镜像不要求 NVIDIA GPU。GPU 驱动由集群运行时通过 `singularity --nv` 注入。
- 运行时迁移已经完成：默认 Jupyter 配置使用前台 `singularity exec`，不依赖 instance、
  fakeroot、动态 writable overlay 或 Apptainer 日志目录。Apptainer backend 仍保留用于兼容
  原环境。

## 推荐路线

不要把 `apptainer.def` 手工重写成 Dockerfile。直接在一个特权 Docker 容器中运行
Apptainer builder，可以继续把仓库中的 definition file 作为唯一镜像定义：

```text
macOS
  -> Docker Desktop Linux VM
       -> Apptainer builder container (linux/amd64, root)
            -> superimage.root.<VERSION>.sif
                 -> 拷贝到 Linux 集群
                      -> singularity exec
```

## 1. 前置检查

在 macOS Terminal 中进入仓库根目录：

```bash
cd /path/to/sharedsandbox
test -f deploy/images/superimage/apptainer.def
docker version
docker info
```

确认目标集群架构。当前项目使用的集群是 `x86_64`：

```bash
ssh USER@CLUSTER 'uname -m'
```

预期输出：

```text
x86_64
```

如果 Mac 是 Apple Silicon，下面的命令会用 QEMU/Rosetta 模拟 amd64。这个镜像依赖很多，
还会编译 OpenSSH，因此构建可能需要数小时。Intel Mac 通常更快。

建议在 Docker Desktop 中至少分配：

- 16 GB 内存，推荐 24–32 GB；
- 8 个 CPU；
- 120 GB 可用 Docker 磁盘空间，推荐 150 GB；同时确保 macOS 宿主机也有足够空闲空间。

镜像定义安装 PyTorch、CUDA toolkit、RAPIDS、FAISS、Transformers 等，构建过程和最终
SIF 都比较大。

## 2. 准备输出目录和 Docker volumes

以下命令都从仓库根目录执行：

```bash
mkdir -p build/superimage
docker volume create aira-apptainer-cache
docker volume create aira-apptainer-tmp
```

使用 Docker volume 保存 Apptainer 下载缓存和构建临时文件，比把大量小文件直接写到
macOS bind mount 通常更快。

选择一个不会与现有镜像混淆的版本号：

```bash
export SUPERIMAGE_VERSION=cu124-v1
```

## 3. 拉取并检查 builder

本文使用发布在 GitHub Container Registry（GHCR）的官方 Apptainer 容器。先拉取固定
版本：

```bash
docker pull --platform linux/amd64 ghcr.io/apptainer/apptainer:1.4.2
```

检查容器中的 Apptainer：

```bash
docker run --rm \
  --platform linux/amd64 \
  ghcr.io/apptainer/apptainer:1.4.2 \
  apptainer version
```

GHCR 镜像没有把 `apptainer` 设置为默认 entrypoint，所以不能只写 `version`；每条
builder 容器命令都要显式写出 `apptainer`。

如果 Docker 提示 amd64 模拟不可用，先在 Docker Desktop 设置中启用 Apple Silicon 上的
Rosetta/x86-64 emulation，然后重启 Docker Desktop。

## 4. 构建 SIF

运行：

```bash
docker run --rm \
  --privileged \
  --platform linux/amd64 \
  -v "$PWD:/workspace" \
  -v aira-apptainer-cache:/root/.apptainer/cache \
  -v aira-apptainer-tmp:/var/tmp/apptainer \
  -e APPTAINER_TMPDIR=/var/tmp/apptainer \
  -w /workspace/deploy/images/superimage \
  ghcr.io/apptainer/apptainer:1.4.2 \
  apptainer build --force \
  "/workspace/build/superimage/superimage.root.${SUPERIMAGE_VERSION}.sif" \
  apptainer.def
```

这里故意没有使用 `--fakeroot`：builder 容器通过 Docker `--privileged` 以 root 身份执行
构建。macOS 本身的 root 权限并不重要，真正执行 Linux 构建的是 Docker Desktop VM。

`-w /workspace/deploy/images/superimage` 不应省略，因为 definition file 的 `%files` 使用了以下相对
路径：

- `build-openssh.sh`
- `entrypoint.sh`
- `pip.requirements.txt`

构建成功后应得到：

```bash
ls -lh "build/superimage/superimage.root.${SUPERIMAGE_VERSION}.sif"
```

### 构建中断后重试

可以直接重新执行同一条 `docker run ... build --force ...` 命令。下载缓存保存在
`aira-apptainer-cache` volume 中，但 `%post` 中的安装步骤仍会重新执行。

如需彻底清理构建缓存：

```bash
docker volume rm aira-apptainer-cache aira-apptainer-tmp
```

这只删除 Docker 构建缓存和临时文件，不删除已经输出到 `build/superimage/` 的 SIF。

## 5. 在 macOS 上做静态检查

先查看 SIF 元数据：

```bash
docker run --rm \
  --privileged \
  --platform linux/amd64 \
  -v "$PWD:/workspace:ro" \
  ghcr.io/apptainer/apptainer:1.4.2 \
  apptainer inspect "/workspace/build/superimage/superimage.root.${SUPERIMAGE_VERSION}.sif"
```

再检查关键命令和 Python 包。Mac 没有 NVIDIA GPU，所以这里不要加 `--nv`：

```bash
docker run --rm \
  --privileged \
  --platform linux/amd64 \
  -v "$PWD:/workspace:ro" \
  ghcr.io/apptainer/apptainer:1.4.2 \
  apptainer exec "/workspace/build/superimage/superimage.root.${SUPERIMAGE_VERSION}.sif" \
  python -c 'import torch, pandas, sklearn, transformers; print(torch.__version__); print(torch.cuda.is_available())'
```

在 Mac 上 `torch.cuda.is_available()` 预期为 `False`，这不表示镜像构建失败。

检查 Jupyter Kernel Gateway：

```bash
docker run --rm \
  --privileged \
  --platform linux/amd64 \
  -v "$PWD:/workspace:ro" \
  ghcr.io/apptainer/apptainer:1.4.2 \
  apptainer exec "/workspace/build/superimage/superimage.root.${SUPERIMAGE_VERSION}.sif" \
  python -m jupyter kernelgateway --version
```

## 6. 生成校验和并传到集群

macOS 使用。先进入输出目录，确保校验文件只记录文件名而不是 Mac 上的目录：

```bash
cd build/superimage
shasum -a 256 \
  "superimage.root.${SUPERIMAGE_VERSION}.sif" \
  > "superimage.root.${SUPERIMAGE_VERSION}.sif.sha256"
cd ../..
```

传输文件，例如：

```bash
scp \
  "build/superimage/superimage.root.${SUPERIMAGE_VERSION}.sif" \
  "build/superimage/superimage.root.${SUPERIMAGE_VERSION}.sif.sha256" \
  USER@CLUSTER:/path/to/shared/sif/
```

大文件传输更推荐支持断点续传的 `rsync`：

```bash
rsync -ah --progress --partial \
  "build/superimage/superimage.root.${SUPERIMAGE_VERSION}.sif" \
  "build/superimage/superimage.root.${SUPERIMAGE_VERSION}.sif.sha256" \
  USER@CLUSTER:/path/to/shared/sif/
```

在集群端验证：

```bash
cd /path/to/shared/sif
sha256sum -c "superimage.root.${SUPERIMAGE_VERSION}.sif.sha256"
```

## 7. 在 Singularity 集群上验证

先进行不依赖 fakeroot 的只读验证。当前集群使用较旧的 Singularity 3.5.2，镜像把
`HOME` 固定成了 `/root`，因此显式换成可写的 `/tmp`：

```bash
export SIF=build/superimage/superimage.root.cu124-v1.sif

singularity inspect "$SIF"
singularity exec --cleanenv "$SIF" env HOME=/tmp python --version
singularity exec --cleanenv "$SIF" env HOME=/tmp python -m jupyter kernelgateway --version
```

在 GPU 计算节点上，先打印宿主机驱动和镜像实际安装的 PyTorch CUDA 版本。不要只根据
`apptainer.def` 中写的版本推断最终环境，因为后续 Conda/Pip 安装可能覆盖它：

```bash
nvidia-smi --query-gpu=driver_version,name --format=csv,noheader

singularity exec --cleanenv "$SIF" env HOME=/tmp \
  python -c 'import torch; print("torch:", torch.__version__); print("built CUDA:", torch.version.cuda)'
```

再使用与当前集群日常任务一致的 `--nv --cleanenv` 和 bind 方式验证。

```bash
singularity exec --nv "$SIF" \
  python -c "import torch; print(\"torch:\", torch.__version__); print(\"built CUDA:\", torch.version.cuda); print(\"CUDA available:\", torch.cuda.is_available()); print(\"GPU:\", torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"unavailable\")"
```

预期结果：

- `torch.cuda.is_available()` 为 `True`；
- 能输出计算节点的 GPU 名称；
- PyTorch 的 built CUDA 不高于宿主机驱动支持的 CUDA API。

## 8. 在本项目中使用

从集群上的仓库根目录执行，源路径换成传回集群的 SIF：

```bash
ln -s /path/to/images/execution-cu124.sif assets/execution.sif
```

`assets/execution.sif` 已存在时先检查其目标，不要覆盖正在使用的镜像。
在 `.env.local` 设置覆盖该文件实际位置的 `ASSET_BIND_ROOT`；本项目不需要修改 Dojo 的镜像版本配置。
GPU 验证应放在有效 allocation 的 GPU step 内执行，不要在登录节点上测试 CUDA。

## 9. vLLM 镜像

优先复用已有 `assets/vllm.sif`，或使用根目录 README 中的作者下载链接。
vLLM 与执行镜像不同：它直接转换已有 Docker image，不需要编译和安装软件，可在当前 HPC 操作。
两条路线任选其一：直接下载根目录 README 的作者 SIF，或者从仓库根目录转换：

```bash
mkdir -p build/vllm
singularity build build/vllm/vllm.sif docker://vllm/vllm-openai:v0.29.0
```

转换只需要可联网的 registry 访问、足够的缓存/临时空间，以及当前站点可用的 Singularity 转换支持；
不要求特权 Docker、fakeroot 或 GPU。使用 Apptainer 时可将命令名替换为 `apptainer`。
有现成 SIF 时直接复用，不要重复转换。完成后链接为 `assets/vllm.sif`。镜像来源固定为 `deploy/images/vllm.def` 中的
`vllm/vllm-openai:v0.29.0`，模型权重不打包进镜像，而是运行时复用 `HF_HOME`。

## 10. 常见构建问题

- `Operation not permitted` / user namespace 错误：构建机缺少所需特权，换用允许构建的 Linux 机器或支持特权容器的 Docker；不要在当前 HPC 反复尝试。
- Apple Silicon 构建慢：必须保留 `--platform linux/amd64`，不能把 ARM SIF 传给 x86_64 集群；模拟不稳定时换原生 x86_64 构建机。
- 磁盘不足或下载截断：同时检查 Docker 虚拟磁盘、临时 volume 和宿主空间；压缩包大小远小于构建峰值空间。
- 包求解失败：保留完整日志，不要静默删掉依赖。记录定义文件、builder 版本和最终 SIF SHA-256；定义并非全部依赖的精确锁文件。
