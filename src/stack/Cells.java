package stack;

import static uk.ac.manchester.tornado.api.enums.DataTransferMode.EVERY_EXECUTION;
import static uk.ac.manchester.tornado.api.enums.DataTransferMode.FIRST_EXECUTION;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Random;

import stack.Cell.Shown;
import uk.ac.manchester.tornado.api.DeviceKernel;
import uk.ac.manchester.tornado.api.GridScheduler;
import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.TaskGraph;
import uk.ac.manchester.tornado.api.TornadoBackend;
import uk.ac.manchester.tornado.api.TornadoExecutionPlan;
import uk.ac.manchester.tornado.api.common.TornadoDevice;
import uk.ac.manchester.tornado.api.enums.MMAShape;
import uk.ac.manchester.tornado.api.enums.TornadoVMBackendType;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.runtime.TornadoRuntimeProvider;
import uk.ac.manchester.tornado.api.tile.DType;
import uk.ac.manchester.tornado.api.tile.DiagMode;
import uk.ac.manchester.tornado.api.tile.FftLayout;
import uk.ac.manchester.tornado.api.tile.FillMode;
import uk.ac.manchester.tornado.api.tile.PartitionView;
import uk.ac.manchester.tornado.api.tile.SideMode;
import uk.ac.manchester.tornado.api.tile.Tile;
import uk.ac.manchester.tornado.api.tile.TileContext;
import uk.ac.manchester.tornado.api.tile.TransposeMode;
import uk.ac.manchester.tornado.api.types.HalfFloat;
import uk.ac.manchester.tornado.api.types.arrays.ByteArray;
import uk.ac.manchester.tornado.api.types.arrays.DoubleArray;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.HalfFloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;
import uk.ac.manchester.tornado.api.types.arrays.LongArray;
import uk.ac.manchester.tornado.cublas.CuBlas;
import uk.ac.manchester.tornado.cublas.CuBlasLt;
import uk.ac.manchester.tornado.cublas.provider.CuBlasLibraryProvider;
import uk.ac.manchester.tornado.cudf.Cudf;
import uk.ac.manchester.tornado.cudf.enums.CudfAggregation;
import uk.ac.manchester.tornado.cudf.enums.CudfType;
import uk.ac.manchester.tornado.cudf.enums.ParquetColumnType;
import uk.ac.manchester.tornado.cudf.provider.CudfLibraryProvider;
import uk.ac.manchester.tornado.cudnn.CuDnn;
import uk.ac.manchester.tornado.cudnn.provider.CuDnnLibraryProvider;
import uk.ac.manchester.tornado.cufft.CuFft;
import uk.ac.manchester.tornado.cufft.provider.CuFftLibraryProvider;
import uk.ac.manchester.tornado.curand.CuRand;
import uk.ac.manchester.tornado.curand.provider.CuRandLibraryProvider;
import uk.ac.manchester.tornado.cusparse.Cusparse;
import uk.ac.manchester.tornado.cusparse.provider.CusparseLibraryProvider;
import uk.ac.manchester.tornado.cutlass.Cutlass;
import uk.ac.manchester.tornado.cuvs.CuVS;
import uk.ac.manchester.tornado.cuvs.CuVSDistance;
import uk.ac.manchester.tornado.nccl.Nccl;
import uk.ac.manchester.tornado.nccl.NcclCommunicator;
import uk.ac.manchester.tornado.nccl.NcclPlanGroup;
import uk.ac.manchester.tornado.nccl.NcclRedOp;
import uk.ac.manchester.tornado.nccl.provider.NcclLibraryProvider;

/**
 * The stack map. Every method below is complete: the task graph, the launch sizes and a check against a host
 * reference. All kernels are KernelContext or TileContext kernels.
 */
public final class Cells {

    static final String JAVA = "Java kernels", TILE = "CUDA Tile", LIBRARY = "Library tasks", RUNTIME = "CUDA runtime";
    private static final int WARM = 3;

    private Cells() {
    }

    static boolean isCuda() {
        return TornadoRuntimeProvider.getTornadoRuntime().getDefaultDevice().getTornadoVMBackend() == TornadoVMBackendType.CUDA;
    }

    public static List<Cell> all() {
        return List.of( //
                new Cell("kc", "KernelContext", JAVA, "threads, shared memory and barriers", () -> true, Cells::blockSums), //
                new Cell("mma", "Tensor cores", JAVA, "FP16 GEMM on mma.sync", Cells::isCuda, Cells::tensorCores), //
                new Cell("dp", "Device launch", JAVA, "a kernel that launches kernels", Cells::isCuda, Cells::deviceLaunch), //
                new Cell("tile", "CUDA Tile", TILE, "GEMM over tiles, no threads named", Cells::isCuda, Cells::tileGemm), //
                new Cell("solverdx", "cuSolverDx", TILE, "Cholesky solve inside a tile kernel", () -> isCuda() && mathDx(), Cells::solverDx), //
                new Cell("blasdx", "cuBLASDx", TILE, "triangular solve inside a tile kernel", () -> isCuda() && mathDx(), Cells::blasDx), //
                new Cell("fftdx", "cuFFTDx", TILE, "FFT convolution inside a tile kernel", () -> isCuda() && mathDx(), Cells::fftDx), //
                new Cell("blas", "cuBLAS", LIBRARY, "SGEMM", () -> isCuda() && CuBlasLibraryProvider.isAvailable(), Cells::blas), //
                new Cell("blaslt", "cuBLASLt", LIBRARY, "GEMM with bias and GELU fused", () -> isCuda() && CuBlasLibraryProvider.isAvailable(), Cells::blasLt), //
                new Cell("fft", "cuFFT", LIBRARY, "2D complex FFT", () -> isCuda() && CuFftLibraryProvider.isAvailable(), Cells::fft), //
                new Cell("conv", "cuDNN", LIBRARY, "2D convolution", () -> isCuda() && CuDnnLibraryProvider.isAvailable(), Cells::conv), //
                new Cell("sdpa", "Flash attention", LIBRARY, "cuDNN fused attention, FP16", () -> isCuda() && CuDnnLibraryProvider.isAvailable(), Cells::attention), //
                new Cell("rand", "cuRAND", LIBRARY, "normal random numbers", () -> isCuda() && CuRandLibraryProvider.isAvailable(), Cells::rand), //
                new Cell("sparse", "cuSPARSE", LIBRARY, "CSR matrix times vector", () -> isCuda() && CusparseLibraryProvider.isAvailable(), Cells::sparse), //
                new Cell("cutlass", "CUTLASS", LIBRARY, "FP16 GEMM on tensor cores", Cells::isCuda, Cells::cutlass), //
                new Cell("cudf", "cuDF", LIBRARY, "Parquet write, read and group-by", () -> isCuda() && CudfLibraryProvider.isAvailable(), Cells::cudf), //
                new Cell("cuvs", "cuVS", LIBRARY, "exact nearest neighbours", () -> isCuda() && CuVS.isAvailable(), Cells::cuvs), //
                new Cell("nccl", "NCCL", LIBRARY, "all-reduce across GPUs", () -> isCuda() && NcclLibraryProvider.isAvailable(), Cells::nccl), //
                new Cell("graph", "CUDA graphs", RUNTIME, "record once, replay in one launch", Cells::isCuda, Cells::cudaGraph), //
                new Cell("streams", isCuda() ? "CUDA streams" : "Concurrent streams", isCuda() ? RUNTIME : "Runtime", "independent tasks run side by side", () -> true, Cells::streams));
    }

    private static boolean mathDx() {
        return Files.isDirectory(Path.of(System.getProperty("tornado.cuda.mathdx.home", "none"), "include"));
    }

    // ------------------------------------------------------------------------------------------ Java kernels

    /** Each block of 256 threads sums its 256 numbers as a tree, in shared memory. */
    static void blockSum(KernelContext ctx, FloatArray in, FloatArray sums) {
        float[] shared = ctx.allocateFloatLocalArray(256);
        shared[ctx.localIdx] = in.get(ctx.globalIdx);
        for (int stride = 128; stride > 0; stride >>= 1) {
            ctx.localBarrier();
            if (ctx.localIdx < stride) {
                shared[ctx.localIdx] += shared[ctx.localIdx + stride];
            }
        }
        ctx.localBarrier();
        if (ctx.localIdx == 0) {
            sums.set(ctx.groupIdx, shared[0]);
        }
    }

    static Shown blockSums() throws Exception {
        int blocks = 4096;
        FloatArray in = random(blocks * 256, 1), sums = new FloatArray(blocks);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, in).task("sum", Cells::blockSum, new KernelContext(), in, sums).transferToHost(EVERY_EXECUTION, sums), //
                new GridScheduler("g.sum", Gpu.threads(blocks * 256, 256)), WARM);
        double worst = 0;
        for (int b = 0; b < blocks; b++) {
            double s = 0;
            for (int i = 0; i < 256; i++) {
                s += in.get(b * 256 + i);
            }
            worst = Math.max(worst, Math.abs(s - sums.get(b)));
        }
        return new Shown(time.get("g.sum"), Cell.within(worst, 1e-4, "host sums"));
    }

    /** Each warp computes a 16 x 16 tile of C = A x B on the tensor cores. */
    static void mmaGemm(KernelContext ctx, HalfFloatArray a, HalfFloatArray b, FloatArray c, int n) {
        int warp = ctx.globalIdx / 32;
        int row = warp / (n / 16) * 16;
        int col = warp % (n / 16) * 16;
        float[] left = ctx.mmaFragment(0.0f);
        float[] right = ctx.mmaFragment(0.0f);
        for (int k = 0; k < n; k += 16) {
            HalfFloat[] fa = ctx.mmaLoadA(a, row, k, n);
            HalfFloat[] fb = ctx.mmaLoadB(b, k, col, n);
            HalfFloat[] fc = ctx.mmaLoadB(b, k, col + 8, n);
            left = ctx.mma(fa, fb, left, MMAShape.M16N8K16);
            right = ctx.mma(fa, fc, right, MMAShape.M16N8K16);
        }
        ctx.mmaStore(left, c, row, col, n);
        ctx.mmaStore(right, c, row, col + 8, n);
    }

    static Shown tensorCores() throws Exception {
        int n = 512;
        HalfFloatArray a = randomHalf(n * n, 2), b = randomHalf(n * n, 3);
        FloatArray c = new FloatArray(n * n);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(FIRST_EXECUTION, a, b).task("gemm", Cells::mmaGemm, new KernelContext(), a, b, c, n).transferToHost(EVERY_EXECUTION, c), //
                new GridScheduler("g.gemm", Gpu.threads(n / 16 * (n / 16) * 32, 128)), WARM);
        return new Shown(time.get("g.gemm"), Cell.within(gemmError(floats(a), floats(b), floats(c), n), 2e-2, "host GEMM"));
    }

    private static final DeviceKernel CHILD = DeviceKernel.of(Cells::fillTriangleRow);

    static void fillTriangleRow(KernelContext ctx, IntArray out, int row, int offset) {
        if (ctx.globalIdx <= row) {
            out.set(offset + ctx.globalIdx, row * 1000 + ctx.globalIdx);
        }
    }

    /** Row r of a triangle has r + 1 entries: one thread per row launches a child kernel of just the right size. */
    static void triangle(KernelContext ctx, IntArray out) {
        int row = ctx.globalIdx;
        ctx.launch(CHILD, (row / 32 + 1) * 32, 32, out, row, row * (row + 1) / 2);
    }

    static Shown deviceLaunch() throws Exception {
        int rows = 256;
        IntArray out = new IntArray(rows * (rows + 1) / 2);
        out.init(-1);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, out).task("rows", Cells::triangle, new KernelContext(), out).transferToHost(EVERY_EXECUTION, out), //
                new GridScheduler("g.rows", Gpu.threads(rows, 32)), WARM);
        int wrong = 0;
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i <= r; i++) {
                wrong += out.get(r * (r + 1) / 2 + i) == r * 1000 + i ? 0 : 1;
            }
        }
        return new Shown(time.get("g.rows"), Cell.require(wrong == 0, "256 child kernels, every entry exact"));
    }

    // ------------------------------------------------------------------------------------------ CUDA Tile

    /** What one tile block does. The tile compiler picks threads, shared memory and the tensor-core instruction. */
    static void tileMatmul(TileContext tc, HalfFloatArray a, HalfFloatArray b, FloatArray c, int n) {
        PartitionView av = tc.partition(tc.view(a, n, n), 64, 32);
        PartitionView bv = tc.partition(tc.view(b, n, n), 32, 64);
        PartitionView cv = tc.partition(tc.view(c, n, n), 64, 64);
        Tile sum = tc.zeros(DType.F32, 64, 64);
        for (int k = 0; k < n / 32; k++) {
            sum = tc.mma(av.load(tc.bidX(), k), bv.load(k, tc.bidY()), sum);
        }
        cv.store(sum, tc.bidX(), tc.bidY());
    }

    static Shown tileGemm() throws Exception {
        int n = 512;
        HalfFloatArray a = randomHalf(n * n, 4), b = randomHalf(n * n, 5);
        FloatArray c = new FloatArray(n * n);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(FIRST_EXECUTION, a, b).task("gemm", Cells::tileMatmul, new TileContext(), a, b, c, n).transferToHost(EVERY_EXECUTION, c), //
                new GridScheduler("g.gemm", Gpu.blocks(n / 64, n / 64)), WARM);
        return new Shown(time.get("g.gemm"), Cell.within(gemmError(floats(a), floats(b), floats(c), n), 2e-2, "host GEMM"));
    }

    static final int SYSTEMS = 4096, ORDER = 16;

    /** One 16 x 16 system per block, solved by NVIDIA's cuSolverDx, which is compiled into this kernel. */
    static void cholesky(TileContext tc, FloatArray a, FloatArray b, FloatArray x) {
        int i = tc.bidX();
        Tile matrix = tc.reshape(tc.partition(tc.view(a, SYSTEMS, ORDER, ORDER), 1, ORDER, ORDER).load(i, 0, 0), ORDER, ORDER);
        Tile rhs = tc.reshape(tc.partition(tc.view(b, SYSTEMS, ORDER, 1), 1, ORDER, 1).load(i, 0, 0), ORDER, 1);
        Tile solution = tc.solver().choleskySolve(matrix, rhs, FillMode.LOWER).get(0);
        tc.partition(tc.view(x, SYSTEMS, ORDER, 1), 1, ORDER, 1).store(tc.reshape(solution, 1, ORDER, 1), i, 0, 0);
    }

    static void triangular(TileContext tc, FloatArray a, FloatArray b, FloatArray x) {
        int i = tc.bidX();
        Tile matrix = tc.reshape(tc.partition(tc.view(a, SYSTEMS, ORDER, ORDER), 1, ORDER, ORDER).load(i, 0, 0), ORDER, ORDER);
        Tile rhs = tc.reshape(tc.partition(tc.view(b, SYSTEMS, ORDER, 1), 1, ORDER, 1).load(i, 0, 0), ORDER, 1);
        Tile solution = tc.blas().triangularSolve(matrix, rhs, FillMode.LOWER, DiagMode.NON_UNIT, SideMode.LEFT, TransposeMode.NO_TRANS);
        tc.partition(tc.view(x, SYSTEMS, ORDER, 1), 1, ORDER, 1).store(tc.reshape(solution, 1, ORDER, 1), i, 0, 0);
    }

    static Shown solverDx() throws Exception {
        return systems(false);
    }

    static Shown blasDx() throws Exception {
        return systems(true);
    }

    /** Builds systems with a known solution, solves them, and compares. */
    private static Shown systems(boolean lower) throws Exception {
        Random r = new Random(6);
        FloatArray a = new FloatArray(SYSTEMS * ORDER * ORDER), b = new FloatArray(SYSTEMS * ORDER), x = new FloatArray(SYSTEMS * ORDER);
        double[] truth = new double[SYSTEMS * ORDER];
        for (int s = 0; s < SYSTEMS; s++) {
            for (int i = 0; i < ORDER; i++) {
                truth[s * ORDER + i] = r.nextDouble() * 2 - 1;
                for (int j = 0; j <= i; j++) {
                    float v = i == j ? ORDER + r.nextFloat() : r.nextFloat() - 0.5f;
                    a.set((s * ORDER + i) * ORDER + j, v);
                    if (i != j) {
                        a.set((s * ORDER + j) * ORDER + i, lower ? 0 : v);
                    }
                }
            }
            for (int i = 0; i < ORDER; i++) {
                double sum = 0;
                for (int j = 0; j < ORDER; j++) {
                    sum += a.get((s * ORDER + i) * ORDER + j) * truth[s * ORDER + j];
                }
                b.set(s * ORDER + i, (float) sum);
            }
        }
        TaskGraph g = new TaskGraph("g").transferToDevice(EVERY_EXECUTION, a, b);
        if (lower) {
            g.task("solve", Cells::triangular, new TileContext(), a, b, x);
        } else {
            g.task("solve", Cells::cholesky, new TileContext(), a, b, x);
        }
        var time = Gpu.run(g.transferToHost(EVERY_EXECUTION, x), new GridScheduler("g.solve", Gpu.blocks(SYSTEMS)), WARM);
        double worst = 0;
        for (int i = 0; i < truth.length; i++) {
            worst = Math.max(worst, Math.abs(truth[i] - x.get(i)));
        }
        return new Shown(time.get("g.solve"), Cell.within(worst, 1e-5, "4,096 known solutions"));
    }

    static final int ROWS = 16384, POINTS = 16;

    /** Circular convolution of 16 rows per block: FFT, product, inverse FFT, all inside one tile kernel. */
    static void convolve(TileContext tc, FloatArray signal, FloatArray filter, FloatArray out) {
        int i = tc.bidX();
        Tile s = tc.fft().rfft(tc.partition(tc.view(signal, ROWS, POINTS), 16, POINTS).load(i, 0), 1, FftLayout.FULL);
        Tile f = tc.fft().rfft(tc.partition(tc.view(filter, ROWS, POINTS), 16, POINTS).load(i, 0), 1, FftLayout.FULL);
        Tile y = tc.fft().irfft(tc.fft().complexMul(s, f), 1, FftLayout.FULL);
        tc.partition(tc.view(out, ROWS, POINTS), 16, POINTS).store(tc.mul(y, 1.0 / POINTS), i, 0);
    }

    static Shown fftDx() throws Exception {
        FloatArray s = random(ROWS * POINTS, 7), f = random(ROWS * POINTS, 8), y = new FloatArray(ROWS * POINTS);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, s, f).task("conv", Cells::convolve, new TileContext(), s, f, y).transferToHost(EVERY_EXECUTION, y), //
                new GridScheduler("g.conv", Gpu.blocks(ROWS / 16)), WARM);
        double worst = 0;
        for (int r = 0; r < ROWS; r++) {
            for (int i = 0; i < POINTS; i++) {
                double sum = 0;
                for (int j = 0; j < POINTS; j++) {
                    sum += s.get(r * POINTS + j) * f.get(r * POINTS + ((i - j) & (POINTS - 1)));
                }
                worst = Math.max(worst, Math.abs(sum - y.get(r * POINTS + i)));
            }
        }
        return new Shown(time.get("g.conv"), Cell.within(worst, 1e-5, "direct convolution"));
    }

    // ------------------------------------------------------------------------------------------ library tasks

    static Shown blas() throws Exception {
        int n = 512;
        FloatArray a = random(n * n, 9), b = random(n * n, 10), c = new FloatArray(n * n);
        // Row-major C = A x B is column-major C = B x A.
        var time = Gpu.run(new TaskGraph("g").transferToDevice(FIRST_EXECUTION, a, b) //
                .libraryTask("gemm", CuBlas::cublasSgemm, 0, 0, n, n, n, 1.0f, b, n, a, n, 0.0f, c, n).transferToHost(EVERY_EXECUTION, c), null, WARM);
        return new Shown(time.get("g.gemm"), Cell.within(gemmError(floats(a), floats(b), floats(c), n), 1e-3, "host GEMM"));
    }

    static Shown blasLt() throws Exception {
        int n = 256;
        FloatArray a = random(n * n, 11), b = random(n * n, 12), c = new FloatArray(n * n), bias = random(n, 13);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(FIRST_EXECUTION, a, b, bias) //
                .libraryTask("gemm", CuBlasLt::ltMatmulGeluBiasFP32, 0, 0, n, n, n, 1.0f, b, n, a, n, 0.0f, c, n, bias).transferToHost(EVERY_EXECUTION, c), null, WARM);
        double worst = 0;
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                double s = bias.get(j);
                for (int k = 0; k < n; k++) {
                    s += a.get(i * n + k) * b.get(k * n + j);
                }
                double gelu = 0.5 * s * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (s + 0.044715 * s * s * s)));
                worst = Math.max(worst, Math.abs(gelu - c.get(i * n + j)));
            }
        }
        return new Shown(time.get("g.gemm"), Cell.within(worst, 1e-3, "host GEMM + GELU"));
    }

    static Shown fft() throws Exception {
        int h = 512, w = 1024, fx = 5, fy = 3;
        FloatArray in = new FloatArray(2 * h * w), out = new FloatArray(2 * h * w);
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                double p = 2 * Math.PI * ((double) fx * x / w + (double) fy * y / h);
                in.set(2 * (y * w + x), (float) Math.cos(p));
                in.set(2 * (y * w + x) + 1, (float) Math.sin(p));
            }
        }
        var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, in).libraryTask("fft", CuFft::cufftForward2dC2C, in, out, h, w).transferToHost(EVERY_EXECUTION, out), null, WARM);
        double worst = 0;
        for (int i = 0; i < h * w; i++) {
            double expected = i == fy * w + fx ? 1 : 0;
            worst = Math.max(worst, Math.max(Math.abs(out.get(2 * i) / (h * w) - expected), Math.abs(out.get(2 * i + 1) / (h * w))));
        }
        return new Shown(time.get("g.fft"), Cell.within(worst, 1e-5, "one plane wave, one peak"));
    }

    static Shown conv() throws Exception {
        int c = 3, k = 4, h = 64, w = 64, r = 5, pad = 2;
        FloatArray in = random(c * h * w, 14), filter = random(k * c * r * r, 15), out = new FloatArray(k * h * w);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, in, filter) //
                .libraryTask("conv", CuDnn::cudnnConv2d, in, filter, out, 1, c, h, w, k, r, r, pad, 1).transferToHost(EVERY_EXECUTION, out), null, WARM);
        double worst = 0;
        for (int o = 0; o < k; o++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    double s = 0;
                    for (int i = 0; i < c * r * r; i++) {
                        int yy = y - pad + i / r % r, xx = x - pad + i % r;
                        if (yy >= 0 && yy < h && xx >= 0 && xx < w) {
                            s += in.get((i / (r * r) * h + yy) * w + xx) * filter.get(o * c * r * r + i);
                        }
                    }
                    worst = Math.max(worst, Math.abs(s - out.get((o * h + y) * w + x)));
                }
            }
        }
        return new Shown(time.get("g.conv"), Cell.within(worst, 1e-2, "direct convolution"));
    }

    static Shown attention() throws Exception {
        int heads = 4, s = 128, d = 64;
        float scale = (float) (1 / Math.sqrt(d));
        HalfFloatArray q = randomHalf(heads * s * d, 16), k = randomHalf(heads * s * d, 17), v = randomHalf(heads * s * d, 18), o = new HalfFloatArray(heads * s * d);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, q, k, v) //
                .libraryTask("sdpa", CuDnn::sdpaForward, q, k, v, o, 1, heads, s, s, d, scale, false).transferToHost(EVERY_EXECUTION, o), null, WARM);
        float[] qf = floats(q), kf = floats(k), vf = floats(v), of = floats(o);
        double worst = 0;
        for (int h = 0; h < heads; h++) {
            for (int i = 0; i < s; i++) {
                double[] weight = new double[s];
                double total = 0;
                for (int j = 0; j < s; j++) {
                    double dot = 0;
                    for (int e = 0; e < d; e++) {
                        dot += qf[(h * s + i) * d + e] * kf[(h * s + j) * d + e];
                    }
                    total += weight[j] = Math.exp(dot * scale);
                }
                for (int e = 0; e < d; e++) {
                    double sum = 0;
                    for (int j = 0; j < s; j++) {
                        sum += weight[j] / total * vf[(h * s + j) * d + e];
                    }
                    worst = Math.max(worst, Math.abs(sum - of[(h * s + i) * d + e]));
                }
            }
        }
        return new Shown(time.get("g.sdpa"), Cell.within(worst, 5e-3, "host attention"));
    }

    static Shown rand() throws Exception {
        int n = 1 << 20;
        FloatArray out = new FloatArray(n);
        var time = Gpu.run(new TaskGraph("g").libraryTask("normal", CuRand::generateNormal, out, 0, n, 0.0f, 1.0f, 42L).transferToHost(EVERY_EXECUTION, out), null, WARM);
        double mean = 0, square = 0;
        for (int i = 0; i < n; i++) {
            mean += out.get(i) / n;
            square += (double) out.get(i) * out.get(i) / n;
        }
        double deviation = Math.sqrt(square - mean * mean);
        // Five standard errors of a million samples.
        return new Shown(time.get("g.normal"), Cell.require(Math.abs(mean) < 5e-3 && Math.abs(deviation - 1) < 5e-3, "1M samples: mean %.4f, deviation %.4f".formatted(mean, deviation)));
    }

    static Shown sparse() throws Exception {
        int side = 512, n = side * side;
        // The five-point Laplacian of a grid.
        IntArray rows = new IntArray(n + 1), cols = new IntArray(5 * n);
        FloatArray values = new FloatArray(5 * n), x = random(n, 19), y = new FloatArray(n);
        double[] expected = new double[n];
        int e = 0;
        for (int i = 0; i < n; i++) {
            rows.set(i, e);
            int[][] around = { { -side, i >= side ? 1 : 0 }, { -1, i % side > 0 ? 1 : 0 }, { 0, 1 }, { 1, i % side < side - 1 ? 1 : 0 }, { side, i < n - side ? 1 : 0 } };
            for (int[] a : around) {
                if (a[1] == 1) {
                    float v = a[0] == 0 ? 4 : -1;
                    cols.set(e, i + a[0]);
                    values.set(e++, v);
                    expected[i] += v * x.get(i + a[0]);
                }
            }
        }
        rows.set(n, e);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, rows, cols, values, x) //
                .libraryTask("spmv", Cusparse::cusparseSpMV, n, n, e, rows, cols, values, x, y).transferToHost(EVERY_EXECUTION, y), null, WARM);
        double worst = 0;
        for (int i = 0; i < n; i++) {
            worst = Math.max(worst, Math.abs(expected[i] - y.get(i)));
        }
        return new Shown(time.get("g.spmv"), Cell.within(worst, 1e-5, "host product, 1.3M entries"));
    }

    static Shown cutlass() throws Exception {
        int n = 512;
        HalfFloatArray a = randomHalf(n * n, 20), b = randomHalf(n * n, 21), c = new HalfFloatArray(n * n);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, a, b).libraryTask("gemm", Cutlass::cutlassHgemm, n, n, n, 1.0f, a, b, 0.0f, c).transferToHost(EVERY_EXECUTION, c), null, WARM);
        return new Shown(time.get("g.gemm"), Cell.within(gemmError(floats(a), floats(b), floats(c), n), 2e-2, "host GEMM"));
    }

    static Shown cudf() throws Exception {
        int n = 1 << 18, groups = 1000;
        Random r = new Random(22);
        IntArray keys = new IntArray(n), back = new IntArray(n), outKeys = new IntArray(n), count = new IntArray(1);
        DoubleArray values = new DoubleArray(n), backValues = new DoubleArray(n), sums = new DoubleArray(n);
        double[] expected = new double[groups];
        for (int i = 0; i < n; i++) {
            int key = r.nextInt(groups), value = r.nextInt(1000);
            keys.set(i, key);
            values.set(i, value);
            expected[key] += value;
        }
        Path file = Files.createTempFile("stack", ".parquet");
        try {
            var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, keys, values) //
                    .libraryTask("write", Cudf::writeParquetColumns, new StringBuilder(file.toString()), "key\nvalue", new int[] { 1, 2 }, //
                            new ParquetColumnType[] { ParquetColumnType.INT32, ParquetColumnType.FLOAT64 }, new boolean[2], new long[] { n }, new IntArray(1), n, keys, new LongArray(1), values, new ByteArray(1), 1, 0) //
                    .libraryTask("read", Cudf::readParquetColumns, new StringBuilder(file.toString()), 0, 0, new int[] { 0, 1 }, new CudfType[] { CudfType.INT32, CudfType.FLOAT64 }, new long[] { n }, n, //
                            back, new LongArray(1), backValues, new ByteArray(1), false) //
                    .libraryTask("group", Cudf::groupAggregate, n, 1, CudfAggregation.SUM.code(), back, backValues, outKeys, sums, count) //
                    .transferToHost(EVERY_EXECUTION, outKeys, sums, count), null, WARM);
            int wrong = count.get(0) == groups ? 0 : 1;
            for (int g = 0; g < count.get(0); g++) {
                wrong += sums.get(g) == expected[outKeys.get(g)] ? 0 : 1;
            }
            return new Shown(time.get("g.group"), Cell.require(wrong == 0, "262k rows through Parquet, 1,000 sums exact"));
        } finally {
            Files.delete(file);
        }
    }

    static Shown cuvs() throws Exception {
        int n = 20_000, dim = 32, queries = 64, k = 5;
        FloatArray data = random(n * dim, 23), query = random(queries * dim, 24), distance = new FloatArray(queries * k);
        LongArray ids = new LongArray(queries * k);
        var time = Gpu.run(new TaskGraph("g").transferToDevice(EVERY_EXECUTION, data, query) //
                .libraryTask("knn", CuVS::bruteForceKnn, data, n, dim, query, queries, k, CuVSDistance.L2_EXPANDED.value(), ids, distance).transferToHost(EVERY_EXECUTION, ids, distance), null, WARM);
        int same = 0;
        for (int q = 0; q < queries; q++) {
            double[] d = new double[n];
            for (int i = 0; i < n; i++) {
                for (int e = 0; e < dim; e++) {
                    double t = data.get(i * dim + e) - query.get(q * dim + e);
                    d[i] += t * t;
                }
            }
            double[] sorted = d.clone();
            Arrays.sort(sorted);
            for (int i = 0; i < k; i++) {
                same += Math.abs(d[(int) ids.get(q * k + i)] - sorted[i]) < 1e-4 ? 1 : 0;
            }
        }
        return new Shown(time.get("g.knn"), Cell.require(same == queries * k, "all 320 neighbours match an exact search"));
    }

    static void rankValues(KernelContext ctx, FloatArray a, int rank) {
        a.set(ctx.globalIdx, (rank + 1) * (ctx.globalIdx % 7 + 1));
    }

    static Shown nccl() throws Exception {
        TornadoBackend backend = TornadoRuntimeProvider.getTornadoRuntime().getBackend(0);
        int ranks = backend.getNumDevices(), n = 1 << 20;
        TornadoDevice[] devices = new TornadoDevice[ranks];
        FloatArray[] data = new FloatArray[ranks];
        TornadoExecutionPlan[] plans = new TornadoExecutionPlan[ranks];
        for (int r = 0; r < ranks; r++) {
            devices[r] = backend.getDevice(r);
            data[r] = new FloatArray(n);
        }
        long best = Long.MAX_VALUE;
        try (NcclCommunicator all = NcclCommunicator.create(devices)) {
            for (int r = 0; r < ranks; r++) {
                TaskGraph g = new TaskGraph("rank" + r).task("fill", Cells::rankValues, new KernelContext(), data[r], r) //
                        .libraryTask("sum", Nccl::allReduceInPlace, all, data[r], NcclRedOp.SUM).transferToHost(EVERY_EXECUTION, data[r]);
                plans[r] = new TornadoExecutionPlan(g.snapshot());
                plans[r].withDevice(devices[r]).withGridScheduler(new GridScheduler("rank" + r + ".fill", Gpu.threads(n, 128)));
            }
            try (NcclPlanGroup group = new NcclPlanGroup(plans)) {
                for (int i = 0; i < WARM; i++) {
                    long t = System.nanoTime();
                    group.execute();
                    best = Math.min(best, System.nanoTime() - t);
                }
            }
            for (TornadoExecutionPlan p : plans) {
                p.close();
            }
        }
        double total = ranks * (ranks + 1) / 2.0;
        int wrong = 0;
        for (FloatArray d : data) {
            for (int i = 0; i < n; i++) {
                wrong += d.get(i) == total * (i % 7 + 1) ? 0 : 1;
            }
        }
        return new Shown(best / 1e3, Cell.require(wrong == 0, ranks + (ranks == 1 ? " rank (one GPU here)" : " ranks") + ", 1M sums exact, whole step timed"));
    }

    // ------------------------------------------------------------------------------------------ CUDA runtime

    static void step(KernelContext ctx, FloatArray in, FloatArray out) {
        out.set(ctx.globalIdx, TornadoMath.sqrt(in.get(ctx.globalIdx) + 1.0f));
    }

    /** Sixteen small kernels in a chain, launched one by one and then as one recorded CUDA graph. */
    static Shown cudaGraph() throws Exception {
        int n = 4096, chain = 16;
        double[] micros = new double[2];
        for (int mode = 0; mode < 2; mode++) {
            FloatArray[] stage = new FloatArray[chain + 1];
            Arrays.setAll(stage, i -> i == 0 ? random(n, 25) : new FloatArray(n));
            GridScheduler grid = new GridScheduler();
            TaskGraph g = new TaskGraph("g").transferToDevice(FIRST_EXECUTION, stage[0]);
            for (int i = 0; i < chain; i++) {
                g.task("t" + i, Cells::step, new KernelContext(), stage[i], stage[i + 1]);
                grid.addWorkerGrid("g.t" + i, Gpu.threads(n, 128));
            }
            g.transferToHost(EVERY_EXECUTION, stage[chain]);
            try (TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot())) {
                plan.withGridScheduler(grid);
                if (mode == 1) {
                    plan.withCUDAGraph();
                }
                micros[mode] = medianMicros(plan, 400);
            }
            double worst = 0;
            for (int i = 0; i < n; i++) {
                double v = stage[0].get(i);
                for (int s = 0; s < chain; s++) {
                    v = Math.sqrt(v + 1);
                }
                worst = Math.max(worst, Math.abs(v - stage[chain].get(i)));
            }
            Cell.within(worst, 1e-6, "host");
        }
        return new Shown(micros[1], "16 kernels: %.0f us one by one, %.0f us as a graph".formatted(micros[0], micros[1]));
    }

    static void busy(KernelContext ctx, FloatArray in, FloatArray out, int rounds) {
        float v = in.get(ctx.globalIdx);
        for (int i = 0; i < rounds; i++) {
            v = TornadoMath.sqrt(v * v + 1.0f) - 0.5f;
        }
        out.set(ctx.globalIdx, v);
    }

    /** Four independent kernels, each too small to fill the GPU: on one stream, then on a pool of streams. */
    static Shown streams() throws Exception {
        int n = 2048, tasks = 4, rounds = 20_000;
        double[] micros = new double[2];
        float[][] results = new float[2][];
        for (int mode = 0; mode < 2; mode++) {
            GridScheduler grid = new GridScheduler();
            FloatArray in = random(n, 26);
            FloatArray[] out = new FloatArray[tasks];
            TaskGraph g = new TaskGraph("g").transferToDevice(FIRST_EXECUTION, in);
            for (int i = 0; i < tasks; i++) {
                g.task("t" + i, Cells::busy, new KernelContext(), in, out[i] = new FloatArray(n), rounds);
                grid.addWorkerGrid("g.t" + i, Gpu.threads(n, 128));
            }
            g.transferToHost(EVERY_EXECUTION, (Object[]) out);
            try (TornadoExecutionPlan plan = new TornadoExecutionPlan(g.snapshot())) {
                plan.withGridScheduler(grid);
                if (mode == 1) {
                    plan.withIntraPlanConcurrency();
                }
                micros[mode] = medianMicros(plan, 40);
            }
            results[mode] = floats(out[tasks - 1]);
        }
        Cell.require(Arrays.equals(results[0], results[1]), "same result on one stream and on several");
        return new Shown(micros[1], isCuda() ? "4 kernels: %.0f us on one stream, %.0f us on several".formatted(micros[0], micros[1])
                : "4 kernels (same result): %.0f us sequential, %.0f us intra-plan concurrent".formatted(micros[0], micros[1]));
    }

    private static double medianMicros(TornadoExecutionPlan plan, int runs) throws Exception {
        double[] t = new double[runs];
        for (int i = -10; i < runs; i++) {
            long start = System.nanoTime();
            plan.execute();
            if (i >= 0) {
                t[i] = (System.nanoTime() - start) / 1e3;
            }
        }
        Arrays.sort(t);
        return t[runs / 2];
    }

    // ------------------------------------------------------------------------------------------ data

    static FloatArray random(int n, long seed) {
        Random r = new Random(seed);
        FloatArray a = new FloatArray(n);
        for (int i = 0; i < n; i++) {
            a.set(i, r.nextFloat() - 0.5f);
        }
        return a;
    }

    static HalfFloatArray randomHalf(int n, long seed) {
        Random r = new Random(seed);
        HalfFloatArray a = new HalfFloatArray(n);
        for (int i = 0; i < n; i++) {
            a.set(i, new HalfFloat(r.nextFloat() - 0.5f));
        }
        return a;
    }

    static float[] floats(FloatArray a) {
        return a.toHeapArray();
    }

    static float[] floats(HalfFloatArray a) {
        float[] f = new float[a.getSize()];
        for (int i = 0; i < f.length; i++) {
            f[i] = a.get(i).getFloat32();
        }
        return f;
    }

    /** Largest difference between C and A x B, row-major, on every 7th row. */
    static double gemmError(float[] a, float[] b, float[] c, int n) {
        double worst = 0;
        for (int i = 0; i < n; i += 7) {
            double[] row = new double[n];
            for (int k = 0; k < n; k++) {
                for (int j = 0; j < n; j++) {
                    row[j] += (double) a[i * n + k] * b[k * n + j];
                }
            }
            for (int j = 0; j < n; j++) {
                worst = Math.max(worst, Math.abs(row[j] - c[i * n + j]));
            }
        }
        return worst;
    }
}
