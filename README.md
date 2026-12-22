# The CUDA stack from Java

![The words JAVA and CUDA dissolve in a fluid](docs/ink.gif)

A live demo of how much of NVIDIA's CUDA stack you can use from plain Java with [TornadoVM](https://github.com/beehive-lab/TornadoVM) 8.3.1.
It has three scenes in one web page: a fluid, a map of 70,000 images, and a wall of 20 small tests that light up only when their result is right.

**[Explore the map of 70,000 images in your browser](https://mikepapadim.github.io/tornadovm-cuda-stack/map/)**, also on a phone, no GPU needed.

## Run it

You need Linux x86_64, an NVIDIA GPU with driver R580 or newer, and `curl tar unzip g++ python3` (or macOS Apple Silicon with `curl tar python3` for the portable Metal cells only; CUDA-only cells report `not installed` and no CUDA wheels are downloaded). Java comes with it.

On macOS Apple Silicon, clone the repo and run `./setup.sh && ./check.sh`, or `./demo.sh` to open the checked stack view (`/?scene=map`). The Ink and Images scenes require CUDA.

**One command for each scene**, with [JBang](https://www.jbang.dev) and no clone:

| Command | What you see |
|---|---|
| `jbang ink@mikepapadim/tornadovm-cuda-stack` | JAVA and CUDA dissolve in a fluid |
| `jbang ink@mikepapadim/tornadovm-cuda-stack HELLO GTC` | the same with your own words |
| `jbang images@mikepapadim/tornadovm-cuda-stack` | 70,000 images sort themselves into groups |
| `jbang stack@mikepapadim/tornadovm-cuda-stack` | 20 parts of the CUDA stack, each one checked |
| `jbang check@mikepapadim/tornadovm-cuda-stack` | the same 20 checks in the terminal, no browser |

No JBang? This runs it without installing it first:

```bash
curl -Ls https://sh.jbang.dev | bash -s - ink@mikepapadim/tornadovm-cuda-stack
```

The page opens by itself. JBang asks once if you trust the source.
The first run downloads about 2.1 GB for `ink` and 3 GB for the others, and the scenes share it. After that a scene starts in under 10 seconds.
Everything is in `~/.cache/tornadovm-cuda-stack`; delete that folder to remove it. Set `CUDA_STACK_HOME` to use another place.

**Or clone it**, to read and change the code:

```bash
git clone --depth 1 https://github.com/mikepapadim/tornadovm-cuda-stack
cd tornadovm-cuda-stack
./setup.sh     # downloads about 3 GB into ./work, changes nothing else on the machine
./demo.sh      # then open http://localhost:8080
```

The install takes 5 GB on disk, and 8 GB while it runs. `./setup.sh --core` leaves out cuDF, cuVS and the image scene. `./check.sh` runs the 20 tests on the terminal, without a browser; `./check.sh fft cuvs` runs only those.

On a remote machine, forward the port with `ssh -L 8080:localhost:8080 you@machine` and open `http://localhost:8080/?jpeg=1`.

## The scenes

**1. Ink.** The words JAVA and CUDA are ink in a fluid of 2048 x 1024 cells. Stir it with the mouse, or type your own words and press `S` to save an 8-second clip to share. `A` shows the motion that one small least-squares solve per image patch recovers from the picture alone, `G` replays the frame as one CUDA graph.

**2. Map of images.** 70,000 pictures of clothes start as noise and find their neighbours. This is exact t-SNE: in every step, every image pushes every other. Click an image to see its closest matches. The [web version](https://mikepapadim.github.io/tornadovm-cuda-stack/map/) replays positions saved by `src/stack/Export.java`.

![70,000 images sort themselves into groups](docs/galaxy.gif)

**3. The stack.** Each box runs one small task on the GPU and compares the answer with a reference on the host. Click a box to read the Java that ran.

![Twenty boxes light up, one for each part of the CUDA stack](docs/stack.gif)

## What runs where

| Part of the CUDA stack | From Java as | Ink | Images | Test |
|---|---|:-:|:-:|:-:|
| CUDA kernels (threads, shared memory, atomics) | `KernelContext` | ● | ● | ● |
| Tensor cores, device-side launch | `KernelContext` | | | ● |
| CUDA Tile | `TileContext` | ● | ● | ● |
| cuSolverDx (MathDx) | `TileContext.solver()` | ● | ● | ● |
| cuBLASDx (MathDx) | `TileContext.blas()` | | ● | ● |
| cuFFTDx (MathDx) | `TileContext.fft()` | | | ● |
| cuBLAS | library task | ● | ● | ● |
| cuBLASLt | library task | | ● | ● |
| cuFFT | library task | ● | | ● |
| cuDNN: convolution | library task | ● | ● | ● |
| cuDNN: fused attention | library task | | | ● |
| cuRAND | library task | ● | ● | ● |
| cuSPARSE | library task | | ● | ● |
| CUTLASS | library task | | ● | ● |
| cuDF | library task | | ● | ● |
| cuVS | library task | | ● | ● |
| NCCL | library task | | | ● |
| CUDA graphs, streams | execution plan | ● | | ● |

TornadoVM compiles the Java kernels to CUDA, and moves data and orders the work for all of it.
`setup.sh` uses NVIDIA's CUDA 13.5 packages. The library tasks call NVIDIA's own libraries on the same GPU buffers, so their speed is NVIDIA's work, not TornadoVM's.
There is no C++ in this repository.

**Not in TornadoVM 8.3.1:** nvCOMPDx, cuTENSOR, CUB, OptiX, and video or JPEG encoding (NVENC, nvJPEG).

## Numbers

RTX 4090, driver 610.57, idle machine. Raw output is in [`results/rtx-4090`](results/rtx-4090); `./bench.sh` writes it again.

| What | Time |
|---|---:|
| Ink: one frame, 16 GPU tasks and the picture back in Java | 1.48 ms |
| Ink: the same frame as one CUDA graph | 1.14 ms |
| Images: one frame, two t-SNE steps and the picture | 17.4 ms |
| Images: one all-pairs kernel in Java, 4.9 billion pairs | 7.21 ms |
| Images: exact neighbours of 70,000 images by cuVS | 74.7 ms |
| Images: attention from 10,000 images to 60,000, CUDA Tile kernel in Java | 2.76 ms |

All 20 tests also pass on an RTX 5060 Ti and an L4 with driver R595, there with NCCL across both cards ([`results/rtx-5060-ti-and-l4`](results/rtx-5060-ti-and-l4)).

On Apple Silicon macOS (Apple M2, macOS 26.6.2, TornadoVM 8.3.1 Metal), the 2 backend-neutral cells (`KernelContext` and `Concurrent streams`, verifying identical output across sequential and intra-plan concurrent execution) pass with `-Dtornado.recover.bailout=False` and the 18 CUDA-only cells report `not installed` ([`results/apple-silicon-metal`](results/apple-silicon-metal)).

Frame times are medians of wall-clock time in Java. Kernel times are medians from Nsight Systems.
The first start takes longer, because it compiles all kernels.

Attention gets 86.0 % of the 10,000 test images right. It is a nearest-neighbour vote with no training, not a competitive classifier.

### Next to NVIDIA's C++

The same MathDx Tile kernels, once as NVIDIA's own C++ samples and once in Java. Both were timed by Nsight Systems, in turn.

| Kernel | C++ sample | Java | C++ with the alignment hint |
|---|---:|---:|---:|
| Least squares, normal equations: 10,000 x (100 x 8) | 97.2 µs | 93.8 µs | 92.1 µs |
| Least squares, Householder QR: 10,000 x (100 x 8) | 87.2 µs | 80.7 µs | 79.9 µs |
| Blocked Cholesky, FP64: 400 x (512 x 512) | 27.26 ms | 26.40 ms | 26.38 ms |

**Java is not faster than C++ here.** The Java version is ahead of the sample because of one hint. TornadoVM tells the compiler that every array is aligned to 16 bytes, which is always true for its buffers, and the sample does not say so.
With `ct::assume_aligned(pointer, 16_ic)` added to the C++, and nothing else, the C++ is slightly faster than Java in all three.
Both use NVIDIA's Tile compiler and the same MathDx routines, so the result to take away is that writing these kernels in Java costs 2 % or less.
One more difference: the C++ normal-equations kernel also stores a success code for each problem and the Java one does not. That is worth about 0.3 µs.

Raw output is in [`cpp-comparison.txt`](results/rtx-4090/cpp-comparison.txt). The Java kernels are in [tornadovm-mathdx-tile-demo](https://github.com/mikepapadim/tornadovm-mathdx-tile-demo).

## How the answers are checked

The GIFs are filmed frame by frame from the live page, so they play at a fixed speed. The times in them are the ones the page measured while filming.

- **Tests:** a box turns on only after its result matches a host reference. A missing library says "not installed". A wrong result turns red.
- **Ink:** after the projection the flow must have almost no divergence, and the recovered motion is compared with the real one.
- **Images:** the 64 components must be orthonormal, the edge weights must add up to 1, and attention predicts the class of 10,000 images it has not seen.
- **No silent fallback:** `-Dtornado.recover.bailout=False` makes a kernel that cannot run on the GPU an error. Otherwise it would run on the CPU and look correct.

## Read the code

| File | What is in it |
|---|---|
| [`src/stack/ink/InkKernels.java`](src/stack/ink/InkKernels.java) | the fluid kernels |
| [`src/stack/ink/Ink.java`](src/stack/ink/Ink.java) | the frame as one task graph |
| [`src/stack/galaxy/GalaxyKernels.java`](src/stack/galaxy/GalaxyKernels.java) | components, neighbour weights, t-SNE, attention |
| [`src/stack/galaxy/Galaxy.java`](src/stack/galaxy/Galaxy.java) | how they connect to cuVS, cuDF, cuSPARSE and the rest |
| [`src/stack/Cells.java`](src/stack/Cells.java) | the 20 tests, a few lines each |

`bench.sh` measures (needs `nsys` and an idle GPU). `tools/media.sh` films the page and makes the GIFs.

## Licences

The code is Apache 2.0. `setup.sh` downloads NVIDIA's packages from PyPI and MathDx Tile from NVIDIA; their own licences apply, and nothing of them is in this repository.
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) is MIT. The fonts Archivo and JetBrains Mono are under the SIL Open Font License.
NVIDIA and CUDA are trademarks of NVIDIA Corporation. Java is a trademark of Oracle. This project is not affiliated with either.
